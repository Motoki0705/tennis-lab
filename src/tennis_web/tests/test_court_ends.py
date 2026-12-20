from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.tennis_scene.analytics.identity.pairs import pair_key
from src.tennis_scene.analytics.player_observations.candidates import SCHEMA
from src.tennis_scene.analytics.player_observations.court_ends import (
    load_c16_documents,
    read_c16_court_ends,
)
from src.tennis_scene.analytics.statistics_attribution import Attribution, Row, Tables
from src.tennis_scene.analytics.statistics_confirmation import ConfirmationRoute
from src.tennis_scene.analytics.statistics_inputs import Contact
from src.tennis_scene.analytics.statistics_outcomes import ShotFacts
from src.tennis_web.backend.app import create_app
from src.tennis_web.backend.shots import ShotProjection, _landing_position
from src.tennis_web.tests.api_support import SECRET
from src.utils.tennis_scoring import Side


def _ends(status: str) -> Row:
    return {
        "team_a_end": {"status": status, "candidates": [{"value": 1}]},
        "team_b_end": {"status": status, "candidates": [{"value": -1}]},
    }


def _c16_fixture(tmp_path: Path, *, opening: str) -> tuple[Path, Tables]:
    rows: list[Row] = []
    for index, status in enumerate(("resolved", "ambiguous", "resolved", "missing"), 1):
        rows.append(
            {
                "clip_id": f"clip_{index}",
                "attempts": [
                    {
                        "source_event_id": "serve",
                        "frame": 9 if index == 3 else 10,
                        "observations": _ends(status),
                    }
                ],
                "observations": _ends(status),
            }
        )
    rows[3]["attempts"].append(
        {
            "source_event_id": "later-serve",
            "frame": 30,
            "observations": _ends("resolved"),
        }
    )
    rows[3]["observations"] = _ends("resolved")
    document = {
        "schema": SCHEMA,
        "schema_version": 1,
        "dataset_id": "fixture",
        "video_id": "match",
        "identity": {"condition": "match_default"},
        "input_sha256": {
            "match_manifest": "a" * 64,
            "match_checksums": "b" * 64,
        },
        "opening_anchor": {
            "source": "operator_opening_team_a_end",
            "clip_id": "clip_1",
            "source_event_id": "serve",
            "team_a_end": 1,
        },
        "teams_by_player": {"a1": "A", "a2": "A", "b1": "B", "b2": "B"},
        "points": rows,
    }
    content = json.dumps(document).encode()
    digest = sha256(content).hexdigest()
    path = tmp_path / f"{digest}.json"
    path.write_bytes(content)
    settings: Row = {
        "opening": opening,
        "identity": "match_default",
        "initial": [{"first_server": None, "team_a_end": None}],
    }
    if opening == "first_server_a":
        settings["opening_evidence"] = {
            "source_event_id": "serve",
            "end": -1,
            "hold_reason": None,
        }
    return path, {
        "ingest_runs": [{"dataset_id": "fixture", "video_id": "match"}],
        "match_sequence_runs": [
            {
                "settings": settings,
                "input_pins": {
                    "c16": digest,
                    "reconstruction_manifest_sha256": "a" * 64,
                    "reconstruction_checksums_sha256": "b" * 64,
                },
            }
        ],
        "clips": [{"id": index, "clip_id": f"clip_{index}"} for index in range(1, 5)],
        "ball_events": [
            {"id": index, "source_event_id": "serve", "frame": 10}
            for index in range(1, 5)
        ],
        "match_sequence_points": [
            {
                "point_id": index,
                "clip_id": index,
                "anchor_event_id": index,
                "facts": {},
            }
            for index in range(1, 5)
        ],
        "team_pair_assignments": [],
        "net_plane_crossings": [],
        "player_identity_maps": [],
    }


@pytest.mark.unit
@pytest.mark.parametrize(
    ("opening", "expected_end", "expected_side"),
    [("unknown", 1, "A"), ("first_server_a", -1, "B")],
    ids=("legacy_uses_c16_roster", "bounded_opening_aligns_c16_roster"),
)
def test_pinned_c16_resolves_only_matching_unambiguous_stored_points(
    tmp_path: Path,
    opening: str,
    expected_end: int,
    expected_side: str,
) -> None:
    _, tables = _c16_fixture(tmp_path, opening=opening)
    evidence = read_c16_court_ends(load_c16_documents(tmp_path), tables, {})
    assert evidence.sides_by_pair[pair_key(("a1", "a2"))] == expected_side
    assert evidence.by_point[1].a_end == expected_end
    assert evidence.by_point[2].a_end is None
    assert evidence.by_point[2].hold_reason == "c16_end_ambiguous"
    assert 3 not in evidence.by_point


@pytest.mark.unit
def test_unmatched_serve_cannot_fill_the_opening_end(tmp_path: Path) -> None:
    _, tables = _c16_fixture(tmp_path, opening="unknown")
    projection = ShotProjection(tables, load_c16_documents(tmp_path))
    assert projection._end({"clip_id": 4, "point_id": 4}, 30) == (
        None,
        None,
        "c16_end_missing",
    )
    assert projection._end({"clip_id": 3, "point_id": 3}, 9) == (
        None,
        None,
        "c16_point_unmatched",
    )


@pytest.mark.unit
def test_load_c16_documents_rejects_changed_bytes(tmp_path: Path) -> None:
    path, _ = _c16_fixture(tmp_path, opening="unknown")
    assert path.stem in load_c16_documents(tmp_path)
    # The JSON still parses and has the same values, but its pin is stale.
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_c16_documents(tmp_path)


@pytest.mark.integration
def test_app_startup_rejects_a_registered_c16_digest_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path, _ = _c16_fixture(tmp_path, opening="unknown")
    path.write_bytes(path.read_bytes() + b"\n")
    monkeypatch.setenv("TENNIS_WEB_C16_DIR", str(tmp_path))
    unused_url = "postgresql+psycopg://localhost/unused_fixture"
    with (
        pytest.raises(ValueError, match="SHA-256 mismatch"),
        TestClient(create_app(unused_url, request_url=unused_url, token_secret=SECRET)),
    ):
        pytest.fail("The invalid C16 registration must fail during startup")


@pytest.mark.unit
def test_sequence_end_requires_agreement_between_persisted_facts() -> None:
    projection = ShotProjection(
        {
            "clips": [],
            "team_pair_assignments": [],
            "net_plane_crossings": [],
            "player_identity_maps": [],
            "match_sequence_points": [
                {"point_id": 1, "facts": {"team_a_end": {"confirmed": 1}}},
                {
                    "point_id": 2,
                    "facts": {
                        "team_a_end": {"confirmed": 1},
                        "server_team": {"confirmed": "A"},
                        "server_side": {"confirmed": -1},
                    },
                },
            ],
        }
    )
    assert projection._end({"clip_id": 1, "point_id": 1}, 10) == (
        1,
        "match_sequence",
        None,
    )
    assert projection._end({"clip_id": 1, "point_id": 2}, 10) == (
        None,
        None,
        "conflicting_team_ends",
    )


@pytest.mark.unit
def test_opponent_reply_does_not_label_the_disputed_geometry_position() -> None:
    view = ShotFacts(event={"id": 1}, attribution=Attribution(), role="return", immediate="legal",
                     immediate_route=ConfirmationRoute.ESTIMATED_REPLY)
    geometry = {"landing_source_kind": "observed", "landing_result": "out_long",
                "first_bounce_x_m": 1.0, "first_bounce_y_m": 12.4}
    shot = Contact(views=(view,), point_id=1, point_reason=None, geometry=geometry)
    assert _landing_position(shot, -1) == (None, "geometry_conflicts_with_shot_outcome")
    assert geometry["landing_result"] == "out_long"


@pytest.mark.unit
def test_measured_landing_with_no_adjudication_stays_unknown() -> None:
    contact = Contact(
        views=(),
        point_id=1,
        point_reason=None,
        landing_call=None,
        geometry={
            "landing_source_kind": "observed",
            "landing_result": "in",
            "first_bounce_x_m": 1.0,
            "first_bounce_y_m": 5.0,
        },
    )
    landing, reason = _landing_position(contact, -1)
    assert reason is None and landing is not None
    assert (landing.x, landing.y, landing.call) == (-1.0, -5.0, "unknown")


@pytest.mark.unit
@pytest.mark.parametrize(
    ("teams", "expected"),
    [((None,), None), (("A", "B"), None), (("A",), "A")],
    ids=("missing", "conflicting_views", "known_local"),
)
def test_hitter_side_uses_the_same_contact_attribution_as_the_filter(
    teams: tuple[Side | None, ...], expected: Side | None,
) -> None:
    pair = pair_key(("b1", "b2"))
    projection = ShotProjection({
        "clips": [{"id": 1, "clip_id": "shot-clip"}],
        "net_plane_crossings": [],
        "player_identity_maps": [
            {"id": 1, "global_player_id": "b1", "resolution_status": "resolved"},
            {"id": 2, "global_player_id": "b2", "resolution_status": "resolved"},
        ],
        "team_pair_assignments": [{
            "clip_id": 2, "pair_key": pair, "scoring_team": "B", "resolution_status": "resolved",
            "first_identity_map_id": 1, "second_identity_map_id": 2,
        }],
    })
    shot = Contact(
        views=tuple(
            ShotFacts(
                {"id": index, "clip_id": 1, "point_id": 1, "frame": 3,
                 "time_s": 0.1, "subtype": "groundstroke_forehand"},
                Attribution(team=team, pair=pair, player="b1"), role="rally",
            )
            for index, team in enumerate(teams, 1)
        ),
        point_id=1,
        point_reason=None,
        geometry=None,
    )
    assert projection.pairs[pair].side == "B"
    assert shot.team == projection.shot(shot, 1).hitter.side == expected
