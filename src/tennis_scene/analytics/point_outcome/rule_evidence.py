"""Ledger evidence shared by rule-point persistence and input validation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from src.tennis_scene.analytics.metrics import POINT_RULE_SOURCE
from src.tennis_scene.analytics.point_outcome.rules import ServeAttempt


def serve_number_reasons(attempts: Sequence[ServeAttempt], opening: str) -> list[str]:
    reasons = []
    for index, attempt in enumerate(attempts):
        if attempt.serve_number is None:
            reasons.append(
                "rule_serve_within_clip_lead_in" if index == 0 else "serve_number_unknown"
            )
        elif index == 0:
            reasons.append(f"rule_first_serve_after_{opening}")
        elif attempts[index - 1].result == "fault":
            reasons.append("rule_fault_transition")
        else:
            reasons.append("rule_let_replay")
    return reasons


def serve_attempt_evidence(
    attempt: ServeAttempt,
    prediction_id: int,
    number_reason: str,
    serve_id: int,
    outcome_id: int | None,
) -> dict[str, Any]:
    """Describe the exact inference and resolved contacts for one attempt."""
    return {
        "source": POINT_RULE_SOURCE,
        "prediction_id": prediction_id,
        "number_reason": number_reason,
        "result_reason": attempt.hold_reason if attempt.result == "unknown" else None,
        "rule_hold_reason": attempt.hold_reason,
        "source_event_id": attempt.source_event_id,
        "outcome_source_event_id": attempt.outcome_event_id,
        "corroborating_bounce_frame": attempt.corroborating_bounce_frame,
        "evidence_ball_event_ids": [item for item in (serve_id, outcome_id) if item is not None],
    }


def _team_at(
    pairs: Sequence[Mapping[str, Any]], side: int | None, frame: int | None
) -> tuple[str | None, int | None, str | None]:
    if side is None or frame is None:
        return None, None, "court_side_undecided"
    rows = [
        row for row in pairs
        if row["court_side"] == side and row["start_frame"] <= frame < row["end_frame"]
    ]
    if len(rows) != 1:
        return None, None, "court_pair_unresolved"
    row = rows[0]
    if row["scoring_team"] is None:
        return None, row["id"], "scoring_team_unresolved"
    return row["scoring_team"], row["id"], None


def resolve_rule_teams(
    pairs: Sequence[Mapping[str, Any]],
    server_side: int | None,
    first_serve: int | None,
    winner_side: int | None,
    terminal: int | None,
) -> tuple[dict[str, str | None], dict[str, Any]]:
    """Resolve both roles from the same S3 intervals used by the ledger."""
    server, server_pair, server_reason = _team_at(pairs, server_side, first_serve)
    winner, winner_pair, winner_reason = _team_at(pairs, winner_side, terminal)
    if (
        server is not None
        and winner is not None
        and (server == winner) != (server_side == winner_side)
    ):
        server = winner = None
        server_reason = winner_reason = "court_side_team_conflict"
    return (
        {"server_team": server, "winner_team": winner},
        {
            "server_frame": first_serve,
            "server_pair_assignment_id": server_pair,
            "server_team_missing_reason": server_reason,
            "winner_frame": terminal,
            "winner_pair_assignment_id": winner_pair,
            "winner_team_missing_reason": winner_reason,
        },
    )
