from __future__ import annotations

from itertools import product
from pathlib import Path
from typing import Any, get_args

import pytest

from scripts.tennis_web.verify_v6 import (
    _compare_point_outcomes,
    _compare_position_point_ends,
    _compare_serve_analysis,
    _require_serve_inventory,
)
from scripts.tennis_web.verify_v6_positions import _require_position_page
from src.tennis_scene.analytics.outcome_gt.vocabulary import TERMINAL_GT_V2_SHA256
from src.tennis_scene.analytics.point_outcome.sequence.evaluation import (
    ReferencePoint,
    References,
)
from src.tennis_scene.analytics.positioning_contract import (
    POSITION_METRIC,
    PositionOutcome,
    PositionPhase,
    PositionZone,
)
from src.utils.tennis_scoring import ScoreCount


@pytest.mark.parametrize("missing", ["all", "one_phase_replaced"])
def test_verifier_requires_all_v6_position_zone_cells(missing: str) -> None:
    cells = [
        {
            "metricId": POSITION_METRIC, "side": side,
            "evidence": {"filters": {"phase": phase, "outcome": outcome, "zone": zone}},
        }
        for side, phase, outcome, zone in product(
            ("A", "B"), get_args(PositionPhase), get_args(PositionOutcome), get_args(PositionZone),
        )
    ]
    if missing == "all":
        cells.clear()
    else:
        cells[0] = cells[len(get_args(PositionOutcome)) * len(get_args(PositionZone))]
    with pytest.raises(ValueError, match="Expected all 36 V6 position zone cells"):
        _compare_position_point_ends({"metrics": cells, "points": []})


def test_verifier_rejects_an_empty_position_page_with_matching_metadata() -> None:
    expected = {"offset": 0, "total": 1, "generation": "current"}
    with pytest.raises(ValueError, match="Position API page has missing or extra rows"):
        _require_position_page({**expected, "positions": []}, expected, [{"id": 1}], {})


@pytest.fixture
def serve_inventory() -> tuple[list[dict[str, Any]], dict[int, int]]:
    stored = {event: 1000 + event for event in range(1, 95)}
    holds = {92: "contact_coordinates_missing", 93: "contact_coordinates_missing",
             94: "trajectory_no_contiguous_samples"}
    return [
        {
            "id": f"sv-{attempt}",
            "shotId": f"s-{event}",
            "evidence": {"ballEventIds": [event], "serveAttemptIds": [attempt]},
            "trajectory": None if event in holds else {"segments": [[[0, 0, -3, 1]]]},
            "trajectoryMissingReason": holds.get(event),
        }
        for event, attempt in stored.items()
    ], stored


def test_verifier_accepts_the_exact_serve_inventory_and_trajectory_holds(
    serve_inventory: tuple[list[dict[str, Any]], dict[int, int]],
) -> None:
    _require_serve_inventory(*serve_inventory)


@pytest.mark.parametrize("change", ["no_rows", "different_shot", "no_trajectories", "different_hold"])
def test_verifier_rejects_serve_or_trajectory_loss(
    serve_inventory: tuple[list[dict[str, Any]], dict[int, int]],
    change: str,
    tmp_path: Path,
) -> None:
    rows, stored = serve_inventory
    match change:
        case "no_rows":
            rows.clear()
        case "different_shot":
            rows[0]["shotId"] = "s-100"
            rows[0]["evidence"]["ballEventIds"] = [100]
        case "no_trajectories":
            for row in rows:
                row.update(trajectory=None, trajectoryMissingReason="contact_coordinates_missing")
        case "different_hold":
            rows[-1]["trajectoryMissingReason"] = "contact_coordinates_missing"
    message = "Serve API inventory" if change in ("no_rows", "different_shot") else "Expected 91"
    # A matching metric inventory could survive shared row or trajectory loss.
    cells = [{"metricId": "serve.mean_speed"}] * 48
    with pytest.raises(ValueError, match=message):
        _compare_serve_analysis(
            {"matchId": "m-1", "generation": "fixture", "serves": rows, "metrics": cells},
            {"generation": "fixture"}, {"id": "m-1", "metrics": cells, "players": []}, tmp_path, stored,
        )


@pytest.mark.parametrize("missing", ["winner_and_cause", "cause_only"])
def test_verifier_rejects_missing_outcomes_even_when_api_and_receipt_agree(
    missing: str,
) -> None:
    clip = "video_000/clip_000"
    reference = References(
        (
            ReferencePoint(
                clip,
                "train",
                after=ScoreCount(points=(1, 0)),
                winner="A",
                server="A",
                terminal_cause="net_error",
                provenance="human_reviewed",
                confidence="high",
            ),
        ),
        {"terminal_cause_exclusions": {}},
    )
    no_winner = missing == "winner_and_cause"
    score = None if no_winner else {"games": [0, 0], "points": [1, 0]}
    row = {
        "clip_id": clip,
        "point_id": 1,
        "winner_team": None if no_winner else "A",
        "winner_source": None if no_winner else "projects_json",
        "winner_hold": "sequence_point_unresolved" if no_winner else None,
        "score_after": score,
        "server_team": None if no_winner else "A",
        "server_player": None,
        "server_player_hold": None,
        "terminal_cause": None,
        "terminal_cause_source": None,
        "terminal_cause_hold": "terminal_gt_label_missing",
        "gt_version": 2,
        "gt_sha256": TERMINAL_GT_V2_SHA256,
        "label_source_kind": "human_reviewed",
        "confidence": "high",
    }
    point = {
        "media": {"clipId": clip},
        "winner": None
        if no_winner
        else {"side": "A", "status": "confirmed", "source": "projects_json"},
        "winnerHoldReason": row["winner_hold"],
        "scoreAfter": {"games": {"A": 0, "B": 0}, "points": {"A": 1, "B": 0}}
        if score
        else None,
        "server": None
        if no_winner
        else {"side": "A", "playerId": None, "displayName": None, "playerHoldReason": None},
        "terminalCause": "unknown",
        "terminalCauseEvidence": None,
        "terminalCauseHoldReason": "terminal_gt_label_missing",
    }
    detail = {
        "players": [],
        "points": [point],
        "pointEndings": {
            "excludedPoints": 1,
            "causes": [{"cause": "net_error", "lost": {"A": None, "B": None}}],
        },
        "coverage": {
            "pointsWithWinner": int(not no_winner),
            "pointsWithConfirmedWinner": int(not no_winner),
        },
    }
    with pytest.raises(
        ValueError, match="winner or score" if no_winner else "terminal cause or hold"
    ):
        _compare_point_outcomes(detail, {"point_outcomes": [row]}, reference)
