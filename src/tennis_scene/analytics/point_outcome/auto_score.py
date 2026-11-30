"""Reconstruct an operator-initialized score from the saved rule point ledger."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from src.tennis_scene.analytics.point_outcome.rules import CourtSide
from src.tennis_scene.analytics.point_outcome.scoring import (
    AnchorPolicy,
    ScoreInput,
    ScoreState,
    reconstruct_scores,
)
from src.tennis_scene.clip_studio.project import (
    MatchSettings,
    count_from_dict,
    count_to_dict,
)
from src.utils.tennis_scoring import Side, require_side

AUTO_SCORE_SOURCE = "auto_score"
AUTO_SCORE_VERSION = "analytics.auto_score.v1"
AUTO_ANCHOR_POLICY: AnchorPolicy = "P0"
SCORE_EVIDENCE = "score_reconstruction"

Row = Mapping[str, Any]


def score_configuration(rules: Row, first_server: Side) -> dict[str, Any]:
    return {
        "source": AUTO_SCORE_SOURCE,
        "estimator_version": AUTO_SCORE_VERSION,
        "anchor_policy": AUTO_ANCHOR_POLICY,
        "rules": dict(rules),
        "first_server": first_server,
    }


def auto_score(row: Row) -> bool:
    return row["score_status"] == "auto" and row.get("score_source") == AUTO_SCORE_SOURCE


def available_score(row: Row) -> bool:
    return row["score_status"] == "confirmed" or auto_score(row)


def _team(row: Row, role: str) -> Side | None:
    team = row[f"{role}_team"]
    return require_side(team, f"rule point {role}") if team is not None else None


def _point_input(
    clip: Row, point: Row, initial_a_side: CourtSide | None, *, opening: bool
) -> ScoreInput:
    key = f"{clip['clip_id']}:{point['point_key']}"
    evidence = point["evidence_json"]
    if point["match_point_key"] is None:
        return ScoreInput(
            key, status="point_missing",
            hold_reason=evidence["match_point_key_missing_reason"],
        )
    server, winner = _team(point, "server"), _team(point, "winner")
    serve_side, winner_side = evidence["server_side"], evidence["winner_side"]
    a_side: CourtSide | None = None
    if server is not None and serve_side is not None:
        a_side = serve_side if server == "A" else (1 if serve_side == -1 else -1)

    # The C3 team labels cite the S3 pairs at the first serve and terminal
    # frames. Agreeing with the rules on service order validates this end map.
    reason = None
    if evidence["server_team_missing_reason"] == "court_side_team_conflict":
        reason = "court_side_team_conflict"
    elif opening and initial_a_side is None:
        reason = "initial_court_side_unavailable"
    elif serve_side is None:
        reason = "serve_side_unresolved"
    elif a_side is None:
        reason = "server_pair_unresolved"
    elif opening and a_side != initial_a_side:
        reason = "initial_court_side_conflict"
    elif winner_side is None:
        reason = "winner_side_unresolved"
    elif winner is None:
        reason = "winner_pair_unresolved"
    return ScoreInput(
        key,
        winner_team=winner,
        winner_side=winner_side,
        serving_court_side=serve_side,
        team_a_court_side=a_side,
        observed_server_team=server,
        hold_reason=reason,
    )


@dataclass(frozen=True)
class AutoScoreLedger:
    points: dict[int, ScoreState]
    empty_clips: dict[int, ScoreState]


def reconstruct_auto_ledger(
    summary: Row, clips: Sequence[Row], points: Sequence[Row]
) -> AutoScoreLedger:
    """Order saved points by source time and invalidate the suffix on a hold."""
    config = summary[SCORE_EVIDENCE]
    match = MatchSettings.from_dict(
        {
            "sides": {"A": "A", "B": "B"},
            "rules": config["rules"],
            "first_server": config["first_server"],
        }
    )
    initial_a_side = summary["team_a_court_side"]
    if initial_a_side is not None and (
        type(initial_a_side) is not int or initial_a_side not in (-1, 1)
    ):
        raise ValueError("Invalid initial court side in the Auto ingest")
    by_clip: dict[int, list[Row]] = defaultdict(list)
    for point in points:
        by_clip[point["clip_id"]].append(point)
    timeline: list[ScoreInput] = []
    locations: list[tuple[int, int | None]] = []
    for clip in sorted(
        clips, key=lambda clip: (clip["global_start_sec"], clip["global_end_sec"], clip["clip_id"])
    ):
        local = sorted(by_clip.pop(clip["id"], ()), key=lambda row: row["start_frame"])
        inference = clip["metadata_json"]["point_inference"]
        if inference["points"] != len(local):
            raise ValueError(f"{clip['clip_id']}: saved point count differs from inference")
        if not local:
            locations.append((clip["id"], None))
            timeline.append(
                ScoreInput(
                    clip["clip_id"], status="point_missing",
                    hold_reason=inference["missing_reason"],
                )
            )
        for point in local:
            locations.append((clip["id"], point["id"]))
            timeline.append(
                _point_input(clip, point, initial_a_side, opening=not timeline)
            )
    if by_clip:
        raise ValueError("Auto score points must belong to the selected clips")
    chain = reconstruct_scores(
        match, timeline, AUTO_ANCHOR_POLICY,
        initial_score=count_from_dict(summary["initial_score"]),
    )
    return AutoScoreLedger(
        {
            point_id: state
            for (_, point_id), state in zip(locations, chain.states, strict=True)
            if point_id is not None
        },
        {
            clip_id: state
            for (clip_id, point_id), state in zip(locations, chain.states, strict=True)
            if point_id is None
        },
    )


def score_columns(state: ScoreState) -> dict[str, Any]:
    restored = state.after is not None
    return {
        "score_status": "auto" if restored else "unknown",
        "score_source": AUTO_SCORE_SOURCE if restored else None,
        "score_before_json": count_to_dict(state.before)
        if restored and state.before is not None
        else None,
        "score_after_json": count_to_dict(state.after) if state.after is not None else None,
    }


def score_evidence(state: ScoreState) -> dict[str, Any]:
    return {
        "expected_server_team": state.server,
        "team_a_court_side": state.team_a_court_side,
        "game_ended": state.game_ended,
        "match_ended": state.match_ended,
        "hold_reason": state.hold_reason,
        "candidate_before": count_to_dict(state.before)
        if state.hold_reason and state.before is not None
        else None,
    }
