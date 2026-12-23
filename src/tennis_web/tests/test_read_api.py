from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.parse import urlsplit
from uuid import UUID

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from psycopg.errors import ReadOnlySqlTransaction
from sqlalchemy import Engine, delete, insert, inspect, select, text, update
from sqlalchemy.exc import DBAPIError
from sqlalchemy.orm import Session

from src.tennis_scene.analytics.__main__ import main
from src.tennis_scene.analytics.db import statistics as statistics_db
from src.tennis_scene.analytics.db.geometry import save_court_net_profile
from src.tennis_scene.analytics.db.models import (
    BallEvent,
    Clip,
    FlightArc,
    MatchContext,
    MetricSnapshot,
    Organization,
    PlayerIdentityMap,
    Point,
    PublishedMatchSummary,
    ServeAttempt,
    ShotGeometryFeature,
    ShotHitterEstimate,
    Team,
    TeamPairAssignment,
)
from src.tennis_scene.analytics.db.statistics import (
    generate_statistics,
    read_statistics_tables,
    statistics_evidence,
)
from src.tennis_scene.analytics.export import json_export_bytes
from src.tennis_scene.analytics.facts.configuration import ingest_configuration
from src.tennis_scene.analytics.facts.policy import derive_policy
from src.tennis_scene.analytics.geometry import (
    LEGACY_BIN_VERSION,
)
from src.tennis_scene.analytics.geometry_inputs import geometry_provenance
from src.tennis_scene.analytics.hitter import DEFAULT_THRESHOLDS
from src.tennis_scene.analytics.identity.pairs import (
    ASSIGNMENT_VERSION,
    MAPPING_VERSION,
    pair_key,
)
from src.tennis_scene.analytics.input_policy import InputPolicy
from src.tennis_scene.analytics.profiles import resolve_profile
from src.tennis_web.backend import tokens
from src.tennis_web.backend.access_store import WEB_SCHEMA, Account, WebSession
from src.tennis_web.backend.admin.__main__ import main as web_admin
from src.tennis_web.backend.app import read_engine
from src.tennis_web.tests.api_support import (
    EMAIL,
    GOOGLE_AUDIENCE,
    LOGIN_AUDIENCE,
    approve_for_matches,
    bearer,
    sign_in,
    token,
    web_client,
)
from tests.integration.tennis_scene.analytics.conftest import postgres_db as postgres_db
from tests.integration.tennis_scene.analytics.test_auto_postgres import (
    _call as _analytics_cli,
)
from tests.integration.tennis_scene.analytics.test_auto_postgres import (
    _owner as _auto_owner,
)
from tests.support.tennis_scene.analytics_ingest import (
    IngestFixture,
    make_ingest_fixture,
)
from tests.support.tennis_scene.auto_match import auto_observations

pytestmark = [pytest.mark.integration, pytest.mark.postgres]
_SCOPE = "fixture/match"


def _persist_observations(db: Engine, owner: int, manifest: str) -> dict[str, int]:
    """Give the fixture measured serve positions and a backhand trajectory."""
    by_event = {
        "e001": (None, -7.0, 6.0),
        "e004": (-1, -7.0, 6.0),
        "e090": (1, 7.0, -6.0),
        "e095": (None, 7.0, -12.5),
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
                            "local_player_index": index,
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
                        scoring_team=None if source_id == "e004" else "A",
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
                            "scoring_team_missing_reason": "scoring_team_unknown"
                            if source_id == "e004" else None,
                            "compatible_hitter_sources": [{
                                "scene_npz_sha256": clip.scene_npz_sha256,
                                "event_component_sha256": event.provenance_json["event_component_sha256"],
                            }],
                        },
                    )
                )
            source = geometry_provenance(vars(clip), manifest)
            arc = FlightArc(
                **common,
                point_id=event.point_id,
                arc_index=1 if source_id in ("e001", "e095") else 0,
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
            quality: dict[str, Any] = source
            if source_id in ("e001", "e004"):
                quality = {
                    **source,
                    "contact_window_fully_observed": True,
                    "contact_x_side": 1,
                    "landing_window_fully_observed": True,
                    "landing_region": "service_box",
                    "speed_source_kind": {"outgoing": "observed"},
                }
            if source_id == "e004":
                quality = {
                    **quality,
                    "trajectory": {
                        "version": "shot_trajectory.v1",
                        "source_kind": "observed",
                        "segments": [[[0.0, 2.0, -7.0, 1.0], [0.1, -3.0, 6.0, 0.03]]],
                    },
                }
            if source_id == "e095":
                quality = {
                    **source,
                    "landing_region": "opponent_half",
                    "contact_zone": {
                        "version": "contact_zone.v1",
                        "zone": "service_line",
                        "missing_reason": None,
                    },
                    "trajectory": {
                        "version": "shot_trajectory.v1",
                        "source_kind": "observed",
                        "segments": [
                            [[0.0, 2.0, 7.0, 1.0], [0.04, 1.5, 5.2, 1.4]],
                            [[0.12, -3.0, -12.5, 0.03]],
                        ],
                    },
                }
            session.add(
                ShotGeometryFeature(
                    **common,
                    ball_event_id=event.id,
                    flight_arc_id=arc.id,
                    profile_id=profile,
                    definition_version="s4_geometry.v4",
                    bin_version=LEGACY_BIN_VERSION,
                    contact_frame=event.frame,
                    contact_time_s=event.time_s,
                    contact_x_m=2.0,
                    contact_y_m=contact_y,
                    contact_height_m=1.0,
                    outgoing_speed_mps={"e004": 30.0, "e001": 20.0}.get(source_id),
                    first_bounce_frame=event.frame + 3,
                    first_bounce_time_s=(event.frame + 3) / clip.fps,
                    first_bounce_x_m=-3.0,
                    first_bounce_y_m=bounce_y,
                    first_bounce_z_m=0.03,
                    landing_source_kind="observed",
                    landing_result="out_long" if source_id == "e095" else "in",
                    quality_json=quality,
                )
            )
            result[source_id] = event.id
        for event, clip in session.execute(
            select(BallEvent, Clip).join(Clip, Clip.id == BallEvent.clip_id).where(
                BallEvent.owner_team_id == owner,
                BallEvent.source_event_id.in_(("e006", "e095")),
            )
        ):
            if event.source_event_id == "e006" and clip.clip_id != "match_001/clip_009":
                continue
            result[event.source_event_id] = event.id
            session.add(
                ShotHitterEstimate(
                    owner_team_id=owner,
                    ball_event_id=event.id,
                    rule_version=DEFAULT_THRESHOLDS.rule_version,
                    resolution_status="resolved",
                    local_player_index=0,
                    local_player_id=0,
                    selected_landmark="left_wrist",
                    evidence_json={
                        "source": "rule",
                        "scene_npz_sha256": event.provenance_json["scene_npz_sha256"],
                        "event_component_sha256": event.provenance_json["event_component_sha256"],
                    },
                )
            )
        return result


def _ingest_match(
    db: Engine,
    fixture: IngestFixture,
    capsys: pytest.CaptureFixture[str],
    *,
    team_slug: str = "test",
) -> tuple[int, int]:
    assert main(["db", "upgrade"]) == 0
    capsys.readouterr()
    with Session(db) as session, session.begin():
        org = Organization(slug=team_slug, name="Web Fixture")
        session.add(org)
        session.flush()
        team = Team(organization_id=org.id, slug=team_slug, name="Test")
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
        tmp_path, duplicate="ambiguous", duplicate_split="test",
    )
    owner, match_id = _ingest_match(postgres_db, fixture, capsys)
    with Session(postgres_db) as session, session.begin():
        duplicate = session.scalars(
            select(Point)
            .join(Clip, Clip.id == Point.clip_id)
            .where(Clip.clip_id == "match_001/clip_010")
        ).one()
        assert duplicate.match_point_key is None
        assert (duplicate.score_status, duplicate.winner_team) == ("confirmed", "A")
        # The ambiguous fixture leaves the annotated events probable. Supply a reviewed
        # local cause to isolate the unresolved cross-clip identity.
        duplicate.terminal_cause = "net_error"
        duplicate.terminal_cause_source = "manual_confirmed"
    shots = _persist_observations(postgres_db, owner, fixture.manifest_sha256)
    with Session(postgres_db) as session, session.begin():
        replayed = session.get_one(BallEvent, shots["e001"])
        served = session.get_one(BallEvent, shots["e004"])
        let_event = session.scalars(
            select(BallEvent).where(
                BallEvent.clip_id == replayed.clip_id,
                BallEvent.source_event_id == "e002",
            )
        ).one()
        # Make the two fixture event windows disjoint so the annotation can
        # establish that the let occurred after the contact.
        replayed.frame_uncertainty = let_event.frame_uncertainty = 0
        let_event_id = let_event.id
        session.add(ServeAttempt(
            owner_team_id=owner, clip_id=replayed.clip_id, point_id=replayed.point_id,
            ball_event_id=replayed.id, attempt_index=0, serve_number=1,
            replay_index=0, result="unknown", source_kind="manual_confirmed",
        ))
        session.add(ServeAttempt(
            owner_team_id=owner, clip_id=served.clip_id, point_id=served.point_id,
            ball_event_id=served.id, attempt_index=1, serve_number=1,
            replay_index=1, result="in", source_kind="manual_confirmed",
        ))
    report = generate_statistics(
        postgres_db,
        match_context_id=match_id,
        owner_team_id=owner,
        manifest_sha256=fixture.manifest_sha256,
    )

    with web_client(postgres_db) as (client, schema):
        assert client.get("/healthz").json() == {"status": "ok"}
        account_id = approve_for_matches(client, postgres_db, schema, [match_id])
        assert (
            web_admin(
                [
                    "media-consent",
                    account_id,
                    str(match_id),
                    "grant",
                    "--by",
                    "test-operator",
                ],
                url=postgres_db.url,
                schema=schema,
            )
            == 0
        )
        route = f"/v0/matches/m-{match_id}"
        response = client.get(route)
        assert response.status_code == 200, response.text
        assert response.headers["content-encoding"] == "gzip"
        assert "accept-encoding" in response.headers["vary"].lower()
        detail = response.json()
        assert detail["title"] == "match_001"
        uncompressed = client.get(route, headers={"Accept-Encoding": "identity"})
        assert "content-encoding" not in uncompressed.headers
        assert uncompressed.json() == detail
        overview = client.get(route, params={"view": "overview"}).raise_for_status().json()
        assert overview["source"] == detail["source"]
        assert overview["metrics"] == [
            cell for cell in detail["metrics"]
            if (cell["condition"] is None and cell["side"] is not None)
            or (cell["playerId"] is not None and (
                cell["condition"] is None or cell["metricId"] in ("point.terminal_cause_count", "shot.type_share")
            ))
        ]
        assert overview["games"] == detail["games"]
        assert overview["pointEndings"] == detail["pointEndings"]
        assert all(not point["shots"] and point["media"]["clipId"] is None for point in overview["points"])
        court = client.get(route, params={"view": "court"}).raise_for_status().json()
        assert court["source"] == detail["source"]
        assert court["metrics"] == [
            cell for cell in detail["metrics"] if cell["metricId"].startswith("conditional.")
            and (cell["side"] is not None or cell["playerId"] is not None)
        ]
        assert any(cell["playerId"] is not None for cell in court["metrics"])
        point_view = client.get(route, params={"view": "points"}).raise_for_status().json()
        assert point_view["points"] == detail["points"]
        assert point_view["metricDefinitions"] == point_view["metrics"] == []
        for view in (detail, overview, court, point_view):
            assert view["source"]["estimationMode"] == "strict"
            assert view["source"]["fallbackReason"] == "best_estimate_unavailable"
            assert view["bestEstimateAvailable"] is False
        assert client.get(route, params={"view": "unknown"}).status_code == 422
        summary = client.get(f"{route}/summary").raise_for_status().json()
        assert summary == {
            key: value for key, value in detail.items()
            if key not in {
                "bestEstimateAvailable", "metricDefinitions", "metrics", "games", "pointEndings", "points",
            }
        }
        strict_summary = client.get(f"{route}/summary", params={"estimationMode": "strict"}).raise_for_status().json()
        assert strict_summary == {**summary, "source": {**summary["source"], "fallbackReason": None}}
        assert client.get("/v0/matches").json() == [strict_summary]
        with postgres_db.begin() as connection:
            connection.execute(delete(PublishedMatchSummary))
        assert client.get("/v0/matches").status_code == 503
        assert client.get(route).status_code == 200
        assert web_admin(["publish-match-list", str(match_id)], url=postgres_db.url, schema=schema) == 0
        assert client.get("/v0/matches").json() == [strict_summary]
        assert client.get("/v0/matches/m-9999").status_code == 404
        assert client.get("/v0/matches/demo-001").status_code == 404
        assert detail["source"]["generation"] == report["generation"]
        with postgres_db.connect() as connection:
            imported = connection.scalar(
                select(MatchContext.created_at).where(MatchContext.id == match_id)
            )
        assert imported is not None and imported.tzinfo is not None
        assert datetime.fromisoformat(detail["importedAt"]) == imported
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
        assert all(player["displayName"] == player["id"] for player in detail["players"])
        assert all(not point["media"]["videoAvailable"] for point in detail["points"])
        assert "insights" not in detail
        duplicate_detail = next(
            point
            for point in detail["points"]
            if point["media"]["clipId"] == "match_001/clip_010"
        )
        assert duplicate_detail["winner"] == {"side": "A", "status": "confirmed", "source": "projects_json"}
        assert duplicate_detail["terminalCause"] == "net_error"
        assert detail["pointEndings"]["excludedPoints"] == 2
        by_cause = {
            row["cause"]: row["lost"] for row in detail["pointEndings"]["causes"]
        }
        assert by_cause["net_error"] == {"A": 0, "B": 1}
        assert by_cause["double_fault"] == {"A": 1, "B": 0}
        assert next(
            row["confirmedLost"] for row in detail["pointEndings"]["causes"] if row["cause"] == "double_fault"
        ) == {"A": 1, "B": 0}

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

        all_shots = client.get(f"{route}/shots", params={"limit": 1}).raise_for_status().json()
        second_page = client.get(f"{route}/shots", params={"limit": 1, "offset": 1}).raise_for_status().json()
        assert all_shots["shots"][0]["id"] != second_page["shots"][0]["id"]
        filtered = client.get(
            f"{route}/shots", params={"stroke": "backhand", "zone": "service_line"}
        ).raise_for_status().json()
        assert filtered["total"] == 1
        assert filtered["generation"] == report["generation"]
        assert filtered["coverage"] == all_shots["coverage"]
        assert filtered["zoneVersion"] == "contact_zone.v1"
        (backhand,) = filtered["shots"]
        assert (backhand["id"], backhand["stroke"], backhand["zone"]) == (
            f"s-{shots['e095']}", "backhand", "service_line",
        )
        assert backhand["hitter"]["side"] == "A"
        assert backhand["outcome"] == {
            "result": "out_long",
            "kind": "reference",
            "source": "geometry_line_call_candidate",
            "holdReason": None,
        }
        assert backhand["landing"]["call"] == "unknown"
        assert backhand["landing"]["practicalCall"] == "out"
        assert backhand["practicalOutcome"] == {"result": "out_long", "sources": ["observed_landing"]}
        assert backhand["trajectoryMissingReason"] is None
        assert backhand["trajectory"]["coordinateSystem"] == "court_pair_a_negative_y"
        assert backhand["trajectory"]["segments"] == [
            [[0.0, -2.0, -7.0, 1.0], [0.04, -1.5, -5.2, 1.4]],
            [[0.12, 3.0, 12.5, 0.03]],
        ]
        assert backhand["trajectory"]["input"]["geometryVersion"] == "s4_geometry.v4"
        assert backhand["trajectory"]["input"]["sceneSchemaVersion"] == 4
        linked = client.get(f"{route}/points/{backhand['pointId']}").raise_for_status().json()
        assert any(shot["id"] == backhand["id"] for shot in linked["shots"])
        empty = client.get(
            f"{route}/shots", params={"stroke": "forehand", "zone": "service_line"}
        ).raise_for_status().json()
        assert (empty["total"], empty["shots"]) == (0, [])
        assert client.get(f"{route}/shots", params={"stroke": "volley_center"}).status_code == 422
        assert client.get(f"{route}/shots", headers={"Authorization": ""}).status_code == 401
        assert client.get("/v0/matches/m-9999/shots").status_code == 404

        wide_page = client.get(f"{route}/shots", params={"limit": 500}).raise_for_status().json()
        assert wide_page["limit"] == 500 and wide_page["offset"] == 0
        assert wide_page["generation"] == all_shots["generation"]
        assert wide_page["coverage"] == all_shots["coverage"]
        unfiltered = wide_page["shots"]
        assert len(unfiltered) == wide_page["total"] == all_shots["total"]
        assert unfiltered[:2] == all_shots["shots"] + second_page["shots"]
        assert client.get(f"{route}/shots", params={"limit": 501}).status_code == 422
        forehand = next(shot for shot in unfiltered if shot["id"] == f"s-{shots['e006']}")
        assert forehand["hitter"] == {
            "side": None, "playerId": "test-a1", "displayName": "test-a1", "status": "estimated",
        }
        selected_player = client.get(f"{route}/shots", params={"playerId": "test-a1"}).raise_for_status().json()
        assert forehand in selected_player["shots"]
        assert selected_player["shots"] == [shot for shot in unfiltered if shot["hitter"]["playerId"] == "test-a1"]
        side_a = client.get(f"{route}/shots", params={"side": "A"}).raise_for_status().json()
        assert side_a["shots"] == [backhand]

        combined = next(
            cell for cell in detail["metrics"]
            if cell["metricId"] == "shot.mean_speed" and cell["side"] == "A"
            and cell["condition"] == "stroke=backhand&zone=service_line"
        )
        assert combined["evidence"]["filters"] == {"bins": {"stroke": "backhand", "zone": "service_line"}}
        assert combined["evidence"]["binVersion"] == "contact_zone.v1"
        miss = next(
            cell for cell in detail["metrics"]
            if cell["metricId"] == "shot.out_long_rate" and cell["side"] == "A"
            and cell["condition"] == "stroke=backhand&zone=service_line"
        )
        assert (miss["value"]["kind"], miss["value"]["value"]) == ("reference", 1.0)
        saved_miss = next(
            row for row in report["metric_snapshots"]
            if str(row["id"]) == miss["evidence"]["snapshotId"]
        )
        assert saved_miss["source_ids"]["numerator_ball_event_ids"] == [shots["e095"]]

        _assert_saved_metrics(detail, report)
        serve_response = client.get(f"{route}/serves").raise_for_status()
        assert serve_response.headers["Cache-Control"] == "private, no-store"
        analysis = serve_response.json()
        assert analysis["matchId"] == detail["id"]
        assert analysis["generation"] == report["generation"]
        serve_ids = {"serve.type_share", "serve.course_share", "serve.mean_speed"}
        assert analysis["metrics"] == [cell for cell in detail["metrics"] if cell["metricId"] in serve_ids]
        let = next(row for row in analysis["serves"] if row["shotId"] == f"s-{shots['e001']}")
        assert (let["result"], let["resultMissingReason"], let["speedKmh"]) == ("let", None, 72.0)
        assert let["evidence"]["resultEventIds"] == [let_event_id]
        assert let["evidence"]["resultBasis"] == "annotated_service_let"
        assert let["outcome"] == {
            "result": "let", "kind": "confirmed", "source": "annotated_service_let", "holdReason": None,
        }
        serve = next(row for row in analysis["serves"] if row["shotId"] == f"s-{shots['e004']}")
        assert (
            serve["serveSide"], serve["serveNumber"], serve["serveType"], serve["result"],
            serve["pointOutcome"], serve["course"], serve["speedKmh"],
        ) == ("deuce", 1, "serve_overhead", "in", "won", "wide", 108.0)
        assert serve["evidence"]["numberBasis"] == "manual_confirmed"
        assert (serve["practicalCourse"], serve["practicalCourseSources"]) == ("wide", [])
        assert serve["outcome"] == {
            "result": "in", "kind": "confirmed", "source": "reviewed_serve_outcome", "holdReason": None,
        }
        assert serve["evidence"]["scoreSource"] == "projects_json"
        assert serve["evidence"]["projectsSha256"] == report["projects_json_sha256"]
        assert serve["trajectoryMissingReason"] is None
        assert serve["trajectory"] == {
            "version": "shot_trajectory.v1",
            "coordinateSystem": "court_pair_a_negative_y",
            "input": {
                "sceneSchemaVersion": 4,
                "sceneSha256": json.loads(
                    (fixture.layout.clip_scene_dir("clip_009") / "scene.json").read_bytes()
                )["exports"]["scene"]["files"]["scene"]["sha256"],
                "geometryVersion": "s4_geometry.v4",
                "observationSha256": None,
            },
            "sourceKind": "observed",
            "segments": [[[0.0, 2.0, -7.0, 1.0], [0.1, -3.0, 6.0, 0.03]]],
        }
        speed = next(
            cell for cell in analysis["metrics"]
            if cell["metricId"] == "serve.mean_speed" and cell["side"] == "A"
            and cell["condition"] == "serve_side=deuce&point_outcome=won"
        )
        assert speed["value"]["value"] == 108.0 and speed["value"]["denominator"] == 1
        assert speed["evidence"]["winnerSource"] == "projects_json"
        assert client.get(f"{route}/serves", headers={"Authorization": ""}).status_code == 401
        assert client.get("/v0/matches/m-9999/serves").status_code == 404

        # Hold both strict inputs while keeping the representative contact and bounce.
        with Session(postgres_db) as session, session.begin():
            geometry = session.scalars(select(ShotGeometryFeature).where(
                ShotGeometryFeature.ball_event_id == shots["e095"]
            )).one()
            geometry.contact_y_m = 7.39
            geometry.landing_source_kind = "estimated"
            geometry.landing_result = "uncertain"
            geometry.quality_json = {
                **geometry.quality_json,
                "line_call_nominal": "out_long",
                "contact_zone": {
                    "version": "contact_zone.v1",
                    "zone": None,
                    "missing_reason": "contact_zone_boundary_spanned",
                },
            }
            serve_geometry = session.scalars(select(ShotGeometryFeature).where(
                ShotGeometryFeature.ball_event_id == shots["e004"],
            )).one()
            serve_geometry.landing_source_kind = "estimated"
            serve_geometry.quality_json = {**serve_geometry.quality_json, "landing_window_fully_observed": False}
            attempt = session.scalars(select(ServeAttempt).where(
                ServeAttempt.ball_event_id == shots["e004"],
            )).one()
            attempt.result = "unknown"
        assert client.get(route).status_code == 409
        with postgres_db.connect() as connection:
            tables, _ = read_statistics_tables(
                connection,
                match_id,
                owner,
                "gt",
                None,
                None,
                fixture.manifest_sha256,
            )
        ingest = tables["ingest_runs"][0]
        unmeasured_groups = (
            ("contact_zone", "contact_zone_boundary_spanned", "geometry"),
            ("landing_result", "landing_uncertain", "geometry_estimated"),
            ("landing_result", "landing_estimated", "geometry_estimated"),
            ("serve_result", "result_unresolved", "geometry_estimated"),
        )
        fact_policy = derive_policy(json_export_bytes({
            "scored_splits": ["train"],
            "scope": {
                "owner_team_id": owner,
                "ingest_run_id": ingest["id"],
                "match_context_id": match_id,
            },
            "inputs": {"ingest": ingest_configuration(ingest)},
            "held_prediction_groups": [
                {
                    "split": "train",
                    "kind": kind,
                    "hold_reason": reason,
                    "prediction_source_kind": source,
                    "count": 1,
                    "held_prediction_correct": 0,
                    "held_prediction_wrong": 0,
                    "held_prediction_evaluated": 0,
                }
                for kind, reason, source in unmeasured_groups
            ],
        }))
        updated = generate_statistics(
            postgres_db, match_context_id=match_id, owner_team_id=owner,
            manifest_sha256=fixture.manifest_sha256,
            fact_policy_payload=fact_policy,
        )
        assert updated["fact_policy_sha256"] == sha256(fact_policy).hexdigest()
        [previous] = client.get("/v0/matches").raise_for_status().json()
        assert previous["metricsStatus"] == "stale"
        assert previous["title"] == "match_001"
        assert previous["source"]["generation"] == report["generation"]
        assert web_admin(["publish-match-list", str(match_id)], url=postgres_db.url, schema=schema) == 0
        [published] = client.get("/v0/matches").raise_for_status().json()
        assert published["metricsStatus"] == "current"
        assert published["title"] == "match_001"
        assert published["source"]["generation"] == updated["generation"]
        estimated = client.get(
            f"{route}/shots", params={"stroke": "backhand", "zone": "service_line"},
        ).raise_for_status().json()
        assert estimated["generation"] == updated["generation"]
        [shot] = estimated["shots"]
        assert shot["zone"] is None and shot["practicalZone"] == "service_line"
        assert shot["outcome"]["result"] is None
        assert shot["practicalOutcome"] == {
            "result": "out_long",
            "sources": ["estimated_landing", "nominal_line_call", "unverified_estimate"],
        }
        updated_cells = client.get(route).raise_for_status().json()["metrics"]
        [estimate] = [
            cell for cell in updated_cells
            if (cell["metricId"], cell["side"], cell["condition"])
            == ("shot.out_long_rate", "A", "stroke=backhand&zone=service_line")
        ]
        assert estimate["value"]["kind"] == "reference"
        assert estimate["value"]["value"] == 1.0
        assert estimate["evidence"]["strictValue"]["kind"] == "unavailable"
        assert estimate["evidence"]["denominator"] == 0
        assert estimate["evidence"]["practical"]["denominator"] == 1
        assert estimate["evidence"]["practical"]["bySource"] == {
            "estimated_landing": 1, "nearest_bin": 1, "nominal_line_call": 1,
            "unverified_estimate": 1,
        }
        first_in = next(cell for cell in updated_cells if cell["metricId"] == "serve.first_in_rate" and cell["side"] == "A")
        estimated_sources = {"estimated_landing": 1, "unverified_estimate": 1}
        assert first_in["evidence"]["practical"]["bySource"] == estimated_sources
        assert first_in["evidence"]["practical"]["denominator"] == first_in["evidence"]["denominator"] + 1
        refreshed_serves = client.get(f"{route}/serves").raise_for_status().json()
        row = next(row for row in refreshed_serves["serves"] if row["shotId"] == f"s-{shots['e004']}")
        assert (row["result"], row["course"], row["practicalCourse"]) == (None, None, "wide")
        assert sorted(row["practicalCourseSources"]) == sorted(estimated_sources)
        assert row["practicalPopulation"]["result"] == "in"
        course = next(
            cell for cell in refreshed_serves["metrics"] if cell["metricId"] == "serve.course_share"
            and cell["side"] == "A" and cell["condition"] == "serve_side=deuce&point_outcome=won&serve_course=wide"
        )
        assert course["value"]["value"] == 1.0
        assert course["evidence"]["denominator"] == 0
        assert course["evidence"]["practical"]["denominator"] == 1
        assert course["evidence"]["practical"]["bySource"] == estimated_sources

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
    definitions = {(item["id"], item["scope"]) for item in detail["metricDefinitions"]}
    assert len(by_id) == len(detail["metrics"]) == len(report["metric_snapshots"])
    assert len(
        {(cell["metricId"], cell["side"], cell["playerId"], cell["condition"]) for cell in by_id.values()}
    ) == len(by_id)
    assert {
        ("rally.contact_count", "match"),
        ("point.terminal_cause_count", "side"),
        ("point.terminal_cause_count", "player"),
        ("point.terminal_cause_count:match", "match"),
    } <= definitions
    causes = {
        json.loads(cell["condition"])["filters"]["terminal_cause"]
        for cell in by_id.values()
        if cell["metricId"] == "point.terminal_cause_count" and cell["side"] == "A"
    }
    assert {"net_error", "double_fault"} <= causes
    endings = {row["cause"]: row for row in detail["pointEndings"]["causes"]}
    for snapshot in report["metric_snapshots"]:
        cell = by_id[str(snapshot["id"])]
        evidence = cell["evidence"]
        assert cell["metricId"].removesuffix(":match") == snapshot["metric_id"]
        assert (evidence["subjectType"], evidence["subjectId"]) == (
            snapshot["subject_type"],
            snapshot["subject_id"],
        )
        if snapshot["subject_type"] == "team":
            assert (cell["metricId"], "side") in definitions
            assert (cell["side"], cell["playerId"]) == (snapshot["subject_id"], None)
            if snapshot["metric_id"] == "point.win_rate":
                assert cell["condition"] is None
        elif snapshot["subject_type"] == "player":
            assert (cell["metricId"], "player") in definitions
            assert (cell["side"], cell["playerId"]) == (None, snapshot["subject_id"])
        else:
            assert (cell["metricId"], "match") in definitions
            assert cell["side"] is cell["playerId"] is None
            assert json.loads(cell["condition"])["subject"] == [
                snapshot["subject_type"],
                snapshot["subject_id"],
            ]
        assert (evidence["numerator"], evidence["denominator"]) == (
            snapshot["numerator"],
            snapshot["denominator"],
        )
        value = evidence["strictValue"]
        assert value.get("value") == snapshot["value"]
        assert (value.get("low"), value.get("high")) == (
            snapshot["lower_bound"],
            snapshot["upper_bound"],
        )
        confirmation = snapshot["filters"]["confirmation_evidence"]
        assert evidence["estimatedInputCount"] == len(confirmation["estimated_inputs"])
        assert "estimated_inputs" not in evidence["filters"]
        if report["estimation_mode"] == "strict":
            assert "estimatedInputBreakdown" not in evidence
        else:
            groups = evidence["estimatedInputBreakdown"]
            assert sum(g["count"] for g in groups) == evidence["estimatedInputCount"]
            assert all(g.keys() == {"rule", "reason", "table", "count"} for g in groups)
            assert {(g["rule"], g["reason"], g["table"]): g["count"] for g in groups} == Counter(
                (i["rule"], i["reason"], i["table"]) for i in confirmation["estimated_inputs"]
            )
        if cell["metricId"] == "point.terminal_cause_count" and cell["side"]:
            ending = endings[snapshot["filters"]["terminal_cause"]]
            assert ending["estimatedInputCount"][cell["side"]] == evidence["estimatedInputCount"]
            if report["estimation_mode"] == "strict":
                assert "estimatedInputBreakdown" not in ending
            else:
                assert ending["estimatedInputBreakdown"][cell["side"]] == evidence["estimatedInputBreakdown"]
        practical = confirmation["practical_estimate"]
        assert cell["value"].get("value") == practical["value"]
        assert evidence["practical"]["estimatedCount"] == practical["estimated_count"]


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
    with web_client(postgres_db) as (_, schema):
        assert (
            web_admin(
                ["db", "downgrade", "0001_web_access"],
                url=postgres_db.url,
                schema=schema,
            )
            == 0
        )
        with postgres_db.begin() as connection:
            connection = connection.execution_options(
                schema_translate_map={WEB_SCHEMA: schema}
            )
            account_id = connection.execute(
                insert(Account)
                .values(google_sub="existing-google", email="prior@example.test")
                .returning(Account.id)
            ).scalar_one()
        assert web_admin(["db", "upgrade"], url=postgres_db.url, schema=schema) == 0
        with postgres_db.connect() as connection:
            connection = connection.execution_options(
                schema_translate_map={WEB_SCHEMA: schema}
            )
            assert connection.scalar(select(Account.id)) == account_id
            assert (
                connection.scalar(
                    text(f"SELECT version_num FROM {schema}.alembic_version")
                )
                == "0003_player_profiles"
            )
            assert set(inspect(connection).get_table_names(schema=schema)) == {
                "accounts",
                "access_requests",
                "account_players",
                "match_grants",
                "media_consents",
                "sessions",
                "player_profiles",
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
    postgres_db: Engine, tmp_path: Path, capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture = make_ingest_fixture(tmp_path)
    media_root = tmp_path / "point-videos"
    media_root.mkdir()
    monkeypatch.setenv("TENNIS_WEB_MEDIA_ROOT", str(media_root))
    monkeypatch.setenv("TENNIS_WEB_MEDIA_ORIGIN", "https://media.example.test")
    monkeypatch.setenv("TENNIS_WEB_MEDIA_SECRET", "fixture media signing key for tests")

    def publish(team_slug: str) -> tuple[int, int, int]:
        owner, match = _ingest_match(postgres_db, fixture, capsys, team_slug=team_slug)
        shots = _persist_observations(postgres_db, owner, fixture.manifest_sha256)
        generate_statistics(
            postgres_db,
            match_context_id=match,
            owner_team_id=owner,
            manifest_sha256=fixture.manifest_sha256,
        )
        return owner, match, shots["e004"]

    owner, match, _ = publish("web-first")
    _, foreign, foreign_shot = publish("web-second")
    route = f"/v0/matches/m-{match}"
    foreign_route = f"/v0/matches/m-{foreign}"
    missing_route = "/v0/matches/m-999999"
    requests = "/v0/account/requests"
    with web_client(postgres_db) as (client, schema):
        assert client.get("/v0/matches").status_code == 401
        assert client.get(f"{route}/points/p-1/media").status_code == 401
        assert (
            client.post(
                requests, json={"sub": "unverified", "email": EMAIL}
            ).status_code
            == 401
        )
        subject = "requested-player"
        sid = sign_in(client, subject)
        google = bearer(token(subject, GOOGLE_AUDIENCE, sid=sid))
        assert client.get("/v0/account", headers=google).status_code == 404
        response = client.post(requests, headers=google)
        assert response.status_code == 200, response.text
        account = response.json()
        assert account == {"id": account["id"], "status": "pending", "role": "player"}
        assert client.post(requests, headers=google).json() == account
        other_sid = sign_in(client, "different-sub")
        assert (
            client.get(
                "/v0/account",
                headers=bearer(token("different-sub", GOOGLE_AUDIENCE, sid=other_sid)),
            ).status_code
            == 404
        )
        account_id = account["id"]
        server = token(account_id, sid=sid)
        assert client.get(route, headers=bearer(token(account_id))).status_code == 401
        assert (
            client.get(
                route, headers=bearer(token(account_id, sid=other_sid))
            ).status_code
            == 401
        )
        tampered = server[:-1] + ("A" if server[-1] != "A" else "B")
        assert client.get(route, headers=bearer(tampered)).status_code == 401
        assert (
            client.get(
                route, headers=bearer(token(account_id, sid=sid, issued_delta=-60))
            ).status_code
            == 401
        )
        assert client.get(route, headers=google).status_code == 401
        assert client.post(requests, headers=bearer(server)).status_code == 401
        client.headers.update(bearer(server))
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
        admin("set-player-name", "test-a1", "選手B", "--match-id", str(foreign))
        admin(
            "media-consent", account_id, str(foreign), "grant", "--by", "test-approver"
        )
        assert client.get("/v0/account", headers=google).json()["status"] == "approved"
        [listed] = client.get("/v0/matches").raise_for_status().json()
        assert listed["id"] == f"m-{match}"
        player = next(player for player in listed["players"] if player["id"] == "test-a1")
        assert player["displayName"] == "test-a1"
        admin("set-player-name", "test-a1", "選手A", "--match-id", str(match))
        admin("set-player-name", "test-a1", "Player Alpha", "--match-id", str(match))
        capsys.readouterr()
        admin("list-player-names")
        assert {row["display_name"] for row in json.loads(capsys.readouterr().out)} == {"Player Alpha", "選手B"}
        [listed] = client.get("/v0/matches").raise_for_status().json()
        assert next(p for p in listed["players"] if p["id"] == "test-a1")["displayName"] == "Player Alpha"
        assert "Player Alpha" in listed["sides"][0]["label"]
        admin("delete-player-name", "test-a1", "--match-id", str(match))
        [listed] = client.get("/v0/matches").raise_for_status().json()
        assert next(p for p in listed["players"] if p["id"] == "test-a1")["displayName"] == "test-a1"
        denied = client.get(foreign_route)
        assert (
            denied.status_code == 404
            and denied.json() == client.get(missing_route).json()
        )
        assert client.get(f"{foreign_route}/points/p-1/media").status_code == 404
        positions_denied = client.get(f"{foreign_route}/positions")
        assert positions_denied.status_code == 404
        assert positions_denied.json() == client.get(f"{missing_route}/positions").json()

        with postgres_db.begin() as connection:
            connection.execute(
                update(PlayerIdentityMap)
                .where(
                    PlayerIdentityMap.owner_team_id == owner,
                    PlayerIdentityMap.global_player_id == "test-a1",
                )
                .values(
                    evidence_json=PlayerIdentityMap.evidence_json.op("||")(
                        {"identity_scope": "different/match"}
                    )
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
                    evidence_json=PlayerIdentityMap.evidence_json.op("||")(
                        {"identity_scope": _SCOPE}
                    )
                )
            )
        response = client.get(route)
        assert response.status_code == 200, response.text
        assert response.headers["Cache-Control"] == "private, no-store"
        point = response.json()["points"][0]
        point_route = f"{route}/points/{point['id']}"
        fallback = {"estimationMode": "strict", "fallbackReason": "best_estimate_unavailable"}
        assert client.get(point_route).json() == {**point, "source": fallback}
        assert point["media"] == {"videoAvailable": False, "clipId": None}
        assert client.get(f"{point_route}/media").status_code == 404
        admin("media-consent", account_id, str(match), "grant", "--by", "test-approver")
        media_route = f"{point_route}/media"
        unavailable = client.get(media_route).raise_for_status().json()
        assert unavailable["clipId"] and unavailable == {
            "source": fallback,
            "clipId": unavailable["clipId"], "videoAvailable": False, "url": None, "expiresAt": None,
        }
        media_path = f"/media/v0/matches/m-{match}/points/{point['id']}/video"
        assert client.get(media_path).status_code == 401
        point_file = media_root / f"m-{match}" / f"{point['id']}.mp4"
        point_file.parent.mkdir()
        outside = tmp_path / "other-video.mp4"
        outside.write_bytes(b"0123456789")
        point_file.symlink_to(outside)
        assert not client.get(media_route).raise_for_status().json()["videoAvailable"]
        point_file.unlink()
        video = b"0123456789" * 512
        point_file.write_bytes(video)

        playback = client.get(media_route).raise_for_status()
        assert playback.json()["source"] == fallback
        assert playback.headers["Cache-Control"] == "private, no-store"
        signed_url = playback.json()["url"]
        assert urlsplit(signed_url).hostname == "media.example.test"
        assert urlsplit(signed_url).path == media_path
        assert client.get(point_route).json()["media"] == {"videoAvailable": True, "clipId": unavailable["clipId"]}
        response = client.get(signed_url, headers={"Authorization": "", "Range": "bytes=2-2049"})
        assert response.status_code == 206 and response.content == video[2:2050]
        assert response.headers["Content-Range"] == "bytes 2-2049/5120"
        assert "content-encoding" not in response.headers
        assert response.headers["Content-Type"] == "video/mp4"
        assert response.headers["Cache-Control"] == "private, no-store"
        head = client.head(signed_url)
        assert head.status_code == 200 and head.headers["Content-Length"] == str(len(video))
        altered_scope = signed_url.replace(f"/m-{match}/", f"/m-{foreign}/")
        assert client.get(altered_scope).status_code == 401
        tampered_url = signed_url[:-1] + ("A" if signed_url[-1] != "A" else "B")
        assert client.get(tampered_url).status_code == 401
        expires = datetime.fromisoformat(playback.json()["expiresAt"]).timestamp()
        with monkeypatch.context() as expired:
            expired.setattr(tokens, "time", SimpleNamespace(time=lambda: expires))
            assert client.get(signed_url).status_code == 401
        admin(
            "media-consent", account_id, str(match), "withdraw", "--by", "test-approver"
        )
        assert client.get(signed_url).status_code == 404
        assert client.get(f"{point_route}/media").status_code == 404
        assert client.get(point_route).json()["media"]["clipId"] is None
        points = client.get(route, params={"view": "points"}).raise_for_status().json()["points"]
        assert next(row for row in points if row["id"] == point["id"])["media"] == point["media"]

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

        with postgres_db.begin() as connection:
            connection.execute(
                update(ShotGeometryFeature)
                .where(ShotGeometryFeature.ball_event_id == foreign_shot)
                .values(contact_x_m=3.0)
            )
        foreign_point_route = f"{foreign_route}/points/{foreign_point}"
        stale_routes = (
            foreign_route,
            foreign_point_route,
            f"{foreign_point_route}/media",
        )
        _assert_stale_scope(
            client, admin, stale_routes, match, foreign, server, other_sid
        )
        wrong_point_route = f"{foreign_route}/points/{point['id']}"
        assert client.get(wrong_point_route).status_code == 404
        assert client.get(f"{wrong_point_route}/media").status_code == 404
        admin(
            "media-consent",
            account_id,
            str(foreign),
            "withdraw",
            "--by",
            "test-approver",
        )
        assert client.get(f"{foreign_point_route}/media").status_code == 404

        second = bearer(token(account_id, sid=sign_in(client, subject)))
        assert client.get("/v0/matches", headers=second).status_code == 200
        admin("stop", account_id, "--by", "test-stopper")
        assert client.get("/v0/matches").status_code == 401
        assert client.get("/v0/matches", headers=second).status_code == 401
        for stale_route in stale_routes:
            assert client.get(stale_route).status_code == 401
        assert client.post(requests, headers=google).status_code == 401
        assert (
            client.post(
                "/v0/sessions", headers=bearer(token(subject, LOGIN_AUDIENCE))
            ).status_code
            == 403
        )
        capsys.readouterr()
        admin("requests", "--status", "stopped")
        (audit,) = json.loads(capsys.readouterr().out)
        assert audit["id"] == account_id and audit["email"] == EMAIL
        assert audit["display_name"] == "Fixture Player"
        assert (
            audit["approved_by"] == "test-approver"
            and audit["stopped_by"] == "test-stopper"
        )
        assert audit["requested_at"] <= audit["approved_at"] <= audit["stopped_at"]


def _assert_stale_scope(
    client: TestClient,
    admin: Callable[..., None],
    stale_routes: tuple[str, ...],
    current_match: int,
    stale_match: int,
    approved_token: str,
    pending_sid: str,
) -> None:
    assert {
        row["id"]: row["metricsStatus"] for row in client.get("/v0/matches").json()
    } == {f"m-{current_match}": "current", f"m-{stale_match}": "stale"}
    pending = (
        client.post(
            "/v0/account/requests",
            headers=bearer(token("different-sub", GOOGLE_AUDIENCE, sid=pending_sid)),
        )
        .raise_for_status()
        .json()["id"]
    )
    pending_headers = bearer(token(pending, sid=pending_sid))
    del client.headers["Authorization"]
    for route in stale_routes:
        assert client.get(route).status_code == 401
        assert client.get(route, headers=pending_headers).status_code == 403
    admin("approve", pending, "--by", "test-approver")
    assert client.get("/v0/matches", headers=pending_headers).json() == []
    for route in stale_routes:
        denied = client.get(route, headers=pending_headers)
        assert denied.status_code == 404
        assert denied.json() == {"detail": "Resource not found"}

    client.headers.update(bearer(approved_token))
    for route in stale_routes:
        stale = client.get(route)
        assert stale.status_code == 409
        assert stale.json() == {"detail": "metrics_stale"}
        assert stale.headers["Cache-Control"] == "private, no-store"


def test_logout_revokes_only_that_session_and_expiry_blocks_live_tokens(
    postgres_db: Engine,
) -> None:
    assert main(["db", "upgrade"]) == 0
    with web_client(postgres_db) as (client, schema):
        subject = "two-sessions"
        assert client.post("/v0/sessions").status_code == 401
        assert client.delete("/v0/session").status_code == 401
        first_sid = sign_in(client, subject)
        google = bearer(token(subject, GOOGLE_AUDIENCE, sid=first_sid))
        assert client.post("/v0/sessions", headers=google).status_code == 401
        response = client.post(
            "/v0/account/requests", headers=google
        ).raise_for_status()
        account = response.json()["id"]
        assert (
            web_admin(
                ["approve", account, "--by", "operator"],
                url=postgres_db.url,
                schema=schema,
            )
            == 0
        )
        second_sid = sign_in(client, subject)
        first = bearer(token(account, sid=first_sid))
        second = bearer(token(account, sid=second_sid))
        assert client.get("/v0/matches", headers=first).status_code == 200
        assert client.get("/v0/matches", headers=second).status_code == 200

        assert client.delete("/v0/session", headers=google).status_code == 204
        assert client.delete("/v0/session", headers=google).status_code == 204
        assert client.get("/v0/account", headers=google).status_code == 401
        assert client.get("/v0/matches", headers=first).status_code == 401
        assert client.get("/v0/matches", headers=second).status_code == 200

        with postgres_db.begin() as connection:
            connection.execution_options(
                schema_translate_map={WEB_SCHEMA: schema}
            ).execute(
                update(WebSession)
                .where(WebSession.id == UUID(second_sid))
                .values(expires_at=datetime.now(UTC) - timedelta(days=1))
            )
        assert client.get("/v0/matches", headers=second).status_code == 401
        assert (
            client.get(
                "/v0/account",
                headers=bearer(token(subject, GOOGLE_AUDIENCE, sid=second_sid)),
            ).status_code
            == 401
        )


def test_strict_only_v19_match_still_checks_its_original_fingerprint(
    postgres_db: Engine, tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture = make_ingest_fixture(tmp_path)
    owner, match_id = _ingest_match(postgres_db, fixture, capsys)
    with monkeypatch.context() as legacy:
        legacy.setattr(statistics_db, "PRACTICAL_STATISTICS_VERSION", "analytics_statistics.v19")
        report = generate_statistics(
            postgres_db, match_context_id=match_id, owner_team_id=owner, manifest_sha256=fixture.manifest_sha256,
        )
    # Recreate the shape stored before either reading wrote input provenance.
    with postgres_db.begin() as connection:
        connection.execute(text("""
            UPDATE metric_snapshots SET filters = filters
              #- '{confirmation_evidence,estimated_inputs}'
              #- '{confirmation_evidence,estimated_input_count}'
              #- '{confirmation_evidence,estimation_mode}'
            WHERE match_context_id = :match
        """), {"match": match_id})
    route = f"/v0/matches/m-{match_id}"
    with web_client(postgres_db) as (client, schema):
        approve_for_matches(client, postgres_db, schema, [match_id])
        detail = client.get(route, params={"view": "overview"}).raise_for_status().json()
        assert detail["source"]["generation"] == report["generation"]
        assert detail["source"]["estimationMode"] == "strict"
        assert detail["bestEstimateAvailable"] is False
        assert detail["metrics"] and all(cell["evidence"]["estimatedInputCount"] == 0 for cell in detail["metrics"])
        with postgres_db.begin() as connection:
            connection.execute(update(BallEvent).where(BallEvent.source_event_id == "e095").values(status="probable"))
        assert client.get(route).status_code == 409


def _assert_match_reading(
    client: TestClient, route: str, detail: dict[str, Any], requested: str, actual: str, reason: str | None,
) -> None:
    params = {"estimationMode": requested}
    source = {"estimationMode": actual, "fallbackReason": reason}
    assert detail["source"]["estimationMode"] == actual
    assert detail["source"]["fallbackReason"] == reason
    summary = client.get(f"{route}/summary", params=params).raise_for_status().json()
    assert summary["source"] == detail["source"]
    for page in ("shots", "serves", "positions"):
        response = client.get(f"{route}/{page}", params=params).raise_for_status().json()
        assert response["generation"] == detail["source"]["generation"]
        assert response["source"] == source
    point = detail["points"][0]
    point_route = f"{route}/points/{point['id']}"
    assert client.get(point_route, params=params).raise_for_status().json() == {**point, "source": source}
    assert client.get(f"{point_route}/media", params=params).raise_for_status().json()["source"] == source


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
    # Only the best-estimate reading admits this probable contact.
    with postgres_db.begin() as connection:
        connection.execute(update(BallEvent).where(BallEvent.id == shots["e095"]).values(status="probable"))

    def generate(*, best: bool = False) -> dict[str, Any]:
        report: dict[str, Any] = generate_statistics(
            postgres_db, match_context_id=match_id, owner_team_id=owner,
            manifest_sha256=fixture.manifest_sha256, mode=mode, best_estimate=best,
            input_sources=dict(InputPolicy.for_mode("gt").sources) if mode == "hybrid" else None,
        )
        return report

    generation = generate()
    snapshot_id = generation["metric_snapshots"][0]["id"]
    route = f"/v0/matches/m-{match_id}"
    with web_client(postgres_db) as (client, schema):
        account_id = approve_for_matches(client, postgres_db, schema, [match_id])
        assert web_admin(
            ["media-consent", account_id, str(match_id), "grant", "--by", "test-operator"],
            url=postgres_db.url, schema=schema,
        ) == 0
        current = client.get(route).raise_for_status().json()
        assert current["metricsStatus"] == "current"
        assert current["source"]["generation"] == generation["generation"]
        assert current["source"]["estimationMode"] == "strict"
        assert current["bestEstimateAvailable"] is False
        _assert_match_reading(client, route, current, "best_estimate", "strict", "best_estimate_unavailable")
        assert client.get(route, params={"estimationMode": "other"}).status_code == 422
        best = generate(best=True)
        assert best["generation"] != generation["generation"]
        assert best["metric_snapshots"][0]["id"] > generation["metric_snapshots"][-1]["id"]
        selected = client.get(route).raise_for_status().json()
        assert selected["source"]["generation"] == best["generation"]
        assert selected["source"]["estimationMode"] == "best_estimate"
        assert selected["bestEstimateAvailable"] is True
        _assert_saved_metrics(selected, best)
        strict = client.get(route, params={"estimationMode": "strict"}).raise_for_status().json()
        assert strict == {
            **current, "bestEstimateAvailable": True, "source": {**current["source"], "fallbackReason": None},
        }
        assert all(cell["evidence"]["estimatedInputCount"] == 0 for cell in strict["metrics"])
        for requested, detail in (("best_estimate", selected), ("strict", strict)):
            _assert_match_reading(client, route, detail, requested, requested, None)
            [backhand] = [
                cell for cell in detail["metrics"]
                if (cell["metricId"], cell["side"], cell["condition"]) == ("shot.miss_rate", "A", "stroke=backhand")
            ]
            if detail is selected:
                assert backhand["value"]["value"] == 1.0
                assert backhand["evidence"]["estimatedInputCount"] == 1
            else:
                assert backhand["value"]["kind"] == "unavailable"
        [published] = client.get("/v0/matches").raise_for_status().json()
        assert published["metricsStatus"] == "current"
        assert published["source"]["generation"] == generation["generation"]
        app = client.app
        assert isinstance(app, FastAPI)
        with app.state.engine.connect() as reader:
            match = dict(
                reader.execute(select(MatchContext).where(MatchContext.id == match_id))
                .mappings().one()
            )
            reads = app.state.match_reads
            cached = reads.read(reader, match)
            with postgres_db.begin() as connection:
                assert statistics_evidence(
                    connection, owner_team_id=owner, snapshot_id=snapshot_id
                )
                connection.execute(
                    update(ShotGeometryFeature)
                    .where(ShotGeometryFeature.ball_event_id == shots["e004"])
                    .values(contact_x_m=3.0)
                )
            assert reads.read(reader, match) is cached and cached.metrics_current
        _assert_stale_generation(postgres_db, client, route, owner, snapshot_id)
        [summary] = client.get("/v0/matches").raise_for_status().json()
        assert summary["source"]["generation"] == current["source"]["generation"]
        assert client.get(f"{route}/summary").status_code == 409
        assert client.get(route, params={"view": "positions"}).status_code == 409
        assert client.get(f"{route}/shots", params={"limit": 500}).status_code == 409
        assert client.get(f"{route}/serves").status_code == 409
        assert client.get(route, params={"estimationMode": "strict"}).status_code == 409


def test_read_api_rejects_stale_auto_generation(
    postgres_db: Engine, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _analytics_cli(capsys, "db", "upgrade")
    owner = _auto_owner(postgres_db)
    root, pin, _, _, _, settings = auto_observations(tmp_path)
    receipt = _analytics_cli(
        capsys,
        "ingest",
        "--mode",
        "auto",
        "--owner-team",
        owner,
        "--match-directory",
        str(root),
        "--manifest-sha256",
        pin,
        "--match-settings",
        str(settings),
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
    with web_client(postgres_db) as (client, schema):
        approve_for_matches(client, postgres_db, schema, [receipt["match_context_id"]])
        detail = client.get(route).raise_for_status().json()
        assert detail["metricsStatus"] == "current"
        [decided] = [point for point in detail["points"] if point["winner"] is not None]
        assert decided["winner"] == {"side": "A", "status": "estimated", "source": "inferred"}
        cause = next(row for row in detail["pointEndings"]["causes"] if row["cause"] == "unreturned")
        assert cause["confirmedLost"] == {"A": None, "B": None}
        assert cause["lost"] == {"A": None, "B": 1}
        assert cause["practical"]["B"]["bySource"] == {"inferred_winner": 1}
        _assert_saved_metrics(detail, generation)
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
