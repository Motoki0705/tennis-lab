from __future__ import annotations

import pytest

from scripts.tennis_web.verify_v6 import _compare_point_outcomes
from src.tennis_scene.analytics.outcome_gt.vocabulary import TERMINAL_GT_V2_SHA256
from src.tennis_scene.analytics.point_outcome.sequence.evaluation import (
    ReferencePoint,
    References,
)
from src.utils.tennis_scoring import ScoreCount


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
        else {"side": "A", "playerId": None, "playerHoldReason": None},
        "terminalCause": "unknown",
        "terminalCauseEvidence": None,
        "terminalCauseHoldReason": "terminal_gt_label_missing",
    }
    detail = {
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
