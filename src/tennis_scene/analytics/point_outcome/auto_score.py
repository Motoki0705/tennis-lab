"""Reconstruct an operator-initialized score from the saved rule point ledger."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from src.tennis_scene.analytics.point_outcome.auto_point import BOUNDARY_KINDS
from src.tennis_scene.analytics.point_outcome.rule_evidence import resolve_rule_teams
from src.tennis_scene.analytics.point_outcome.score_candidates import (
    MAX_SCORE_CANDIDATES,
    CandidateStep,
    ObservationPolicy,
    ScoreTransition,
    reconstruct_score_candidates,
)
from src.tennis_scene.analytics.point_outcome.scoring import (
    AnchorPolicy,
    ScoreInput,
    side_for_team,
)
from src.tennis_scene.human_annotation.project import (
    MatchSettings,
    count_from_dict,
    count_to_dict,
    score_rules_from_dict,
)
from src.utils.tennis_scoring import CountPair, CourtEnd, Side, require_side

AUTO_SCORE_SOURCE = "auto_score"
AUTO_SCORE_VERSION = "analytics.auto_score.v4"
AUTO_SCORE_OBSERVATIONS: ObservationPolicy = "service"
AUTO_ANCHOR_POLICY: AnchorPolicy = "P0"
SCORE_EVIDENCE = "score_reconstruction"

Row = Mapping[str, Any]

# C3 point holds include reasons propagated from flight and landing evidence.
# Keep the policy closed so a new C3 hold needs an explicit scoring decision.
_SCORE_STOP_BY_POINT_HOLD: dict[str | None, bool] = {
    None: False,
    "hitter_side_unknown": False,
    "intercepted_before_bounce": False,
    "landing_unavailable": False,
    "near_line": False,
    "net_stopped": False,
    "no_decisive_contact": False,
    "no_landing": False,
    "point_truncated": False,
    "second_bounce_side_unresolved": False,
    "self_court_bounce": False,
    "serve_result_unknown": False,
    "service_box_side_unknown": False,
    "tracking_gap": False,
    "flight_gap_boundary_uncertain": False,
    "flight_gap_contact_possible": False,
    "flight_gap_missing_measured_anchors": False,
    "trajectory_insufficient_samples": False,
    "trajectory_missing_3d": False,
    "trajectory_coverage_gap": False,
    "trajectory_residual_too_large": False,
    "trajectory_flights_disagree": False,
    "trajectory_time_unresolved": False,
    "trajectory_ground_contact_unresolved": False,
    "uncertain_contact": False,
    "uncertain_landing": False,
    "ambiguous_event_order": True,
    "bounce_outside_point": True,
    "contact_side_unknown": True,
    "first_fault_without_second_serve": True,
    "legal_serve_followed_by_serve": True,
    "let_after_bounce": True,
    "multiple_points_or_server_conflict": True,
    "net_fault_followed_by_contact": True,
    "no_live_contact": True,
    "point_boundary": True,
    "point_start_unresolved": True,
    "same_side_or_unresolved_consecutive_contacts": True,
    "serve_attempt_number_unknown": True,
    "serve_contact_uncertain": True,
    "serve_not_observed": True,
    "serve_restart_tracking_gap": True,
    "serve_restart_unknown_contact": True,
    "serve_restart_unresolved": True,
    "serve_volley_net_contact_unresolved": True,
    "service_fault_followed_by_return": True,
    "service_let": True,
    "service_let_without_replay": True,
    "terminal_landing_followed_by_contact": True,
    "unknown_contact": True,
    "unknown_event": True,
}

# These holds can make the first detected serve disagree with the actual point's server.
UNRELIABLE_SERVICE_HOLDS = frozenset({
    "ambiguous_event_order",
    "legal_serve_followed_by_serve",
    "multiple_points_or_server_conflict",
    "serve_restart_tracking_gap",
    "serve_restart_unknown_contact",
    "serve_restart_unresolved",
})


def stops_on_point_hold(hold: str | None) -> bool:
    try:
        return _SCORE_STOP_BY_POINT_HOLD[hold]
    except (KeyError, TypeError) as exc:
        raise ValueError(f"Unknown rule point hold reason {hold!r}") from exc


def score_configuration(rules: Row, first_server: Side) -> dict[str, Any]:
    score_rules_from_dict(rules)
    return {
        "source": AUTO_SCORE_SOURCE,
        "estimator_version": AUTO_SCORE_VERSION,
        "anchor_policy": AUTO_ANCHOR_POLICY,
        "rules": dict(rules),
        "first_server": first_server,
        "observation_policy": AUTO_SCORE_OBSERVATIONS,
        "candidate_limit": MAX_SCORE_CANDIDATES,
    }


def auto_score(row: Row) -> bool:
    return row["score_status"] == "auto" and row.get("score_source") == AUTO_SCORE_SOURCE


def available_score(row: Row) -> bool:
    return row["score_status"] == "confirmed" or auto_score(row)


def _team(row: Row, role: str) -> Side | None:
    team = row[f"{role}_team"]
    return require_side(team, f"rule point {role}") if team is not None else None


def _paired_observation(
    point: Row, teams: Mapping[str, str | None], binding: Row, role: str,
) -> tuple[Side, CourtEnd, dict[str, Any]] | None:
    evidence = point["evidence_json"]
    team = _team(point, role)
    assignment = binding[f"{role}_pair_assignment_id"]
    if (
        team is None
        or team != teams[f"{role}_team"]
        or assignment != evidence.get(f"{role}_pair_assignment_id")
    ):
        return None
    side = evidence[f"{role}_side"]
    return team, side, {
        "team": team, "court_side": side, "frame": binding[f"{role}_frame"],
        "pair_assignment_id": assignment,
    }


def _candidate_input(
    clip: Row, point: Row, pairs: Sequence[Row], policy: ObservationPolicy,
    *, oracle: bool,
) -> tuple[ScoreInput, dict[str, Any]]:
    key = f"{clip['clip_id']}:{point['point_key']}"
    evidence = point["evidence_json"]
    hold = evidence.get("hold_reason")
    try:
        stop = stops_on_point_hold(hold)
    except ValueError as exc:
        raise ValueError(f"{key}: {exc}") from exc
    observations: dict[str, Any] = {"point_inference_hold": hold}
    if hold is not None and (decision := evidence.get("point_decision")) is not None:
        observations["point_prediction"] = decision
    if stop and not oracle:
        return ScoreInput(key, hold_reason=hold), observations
    if point["match_point_key"] is None:
        return ScoreInput(
            key, status="point_missing", hold_reason=evidence["match_point_key_missing_reason"],
        ), observations
    teams, binding = resolve_rule_teams(
        pairs, evidence.get("server_side"), evidence.get("server_frame"),
        evidence.get("winner_side"), evidence.get("winner_frame"),
    )
    service_hold = None
    if binding["server_team_missing_reason"] == "court_side_team_conflict":
        service_hold = "court_side_team_conflict"
    elif hold in UNRELIABLE_SERVICE_HOLDS:
        service_hold = hold
    if service_hold is not None:
        observations["service_observation_hold"] = service_hold
        if not oracle:
            return ScoreInput(key, hold_reason=service_hold), observations

    server = _paired_observation(point, teams, binding, "server") if service_hold is None else None
    winner = _paired_observation(point, teams, binding, "winner") if hold is None else None
    end = (server or winner) if policy == "service_and_end" else None
    a_side = side_for_team(end[0], end[1]) if end is not None else None
    return ScoreInput(
        key,
        winner_team=winner[0] if winner else None,
        observed_server_team=server[0] if server else None,
        serving_court_side=server[1] if server and end else None,
        team_a_court_side=a_side,
    ), {
        "service": server[2] if server else None,
        "winner": winner[2] if winner else None,
        "end": {**end[2], "team_a_court_side": a_side} if end else None,
        **observations,
    }


@dataclass(frozen=True)
class CandidateScoreState:
    step: CandidateStep[ScoreTransition]
    observations: dict[str, Any]


@dataclass(frozen=True)
class AutoScoreLedger:
    points: dict[int, CandidateScoreState]
    empty_clips: dict[int, CandidateScoreState]


def _point_prediction_weights(
    transitions: Sequence[ScoreTransition], evidence: Mapping[str, Any]
) -> list[float] | None:
    decision = evidence.get("point_prediction")
    if decision is None:
        return None
    scores: dict[int, float] = {}
    for row in decision["hypotheses"]:
        if (side := row["winner_side"]) is not None:
            scores[side] = max(row["weight"], scores.get(side, 0.0))

    def preference(edge: ScoreTransition) -> float:
        side = side_for_team(edge.winner, edge.before.team_a_court_side)
        return scores.get(side, 0.0)

    return [preference(edge) for edge in transitions]


def reconstruct_auto_ledger(
    summary: Row, clips: Sequence[Row], points: Sequence[Row], pairs: Sequence[Row] = (),
) -> AutoScoreLedger:
    """Reconstruct the versioned score ledger from the saved automatic observations."""
    config = summary[SCORE_EVIDENCE]
    inference = summary.get("point_inference")
    boundaries = inference.get("boundaries") if isinstance(inference, Mapping) else None
    if boundaries not in BOUNDARY_KINDS:
        raise ValueError(f"Unknown point boundary source in Auto ingest: {boundaries!r}")
    oracle = boundaries == "oracle_clip"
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
    pairs_by_clip: dict[int, list[Row]] = defaultdict(list)
    for pair in pairs:
        pairs_by_clip[pair["clip_id"]].append(pair)
    timeline: list[ScoreInput] = []
    locations: list[tuple[int, int | None]] = []
    observations: list[dict[str, Any]] = []
    score_gap = summary.get("score_gap_before_clip")
    if score_gap is not None and not any(clip["clip_id"] == score_gap for clip in clips):
        raise ValueError("Score gap does not precede a retained clip")
    for clip in sorted(
        clips, key=lambda clip: (clip["global_start_sec"], clip["global_end_sec"], clip["clip_id"])
    ):
        local = sorted(by_clip.pop(clip["id"], ()), key=lambda row: row["start_frame"])
        inference = clip["metadata_json"].get("point_inference")
        if not isinstance(inference, Mapping) or inference.get("boundaries") != boundaries:
            raise ValueError(f"{clip['clip_id']}: Point boundaries disagree with the Auto ingest")
        if inference["points"] != len(local):
            raise ValueError(f"{clip['clip_id']}: saved point count differs from inference")
        gap_before = clip["clip_id"] == score_gap
        if not local:
            locations.append((clip["id"], None))
            observations.append({})
            timeline.append(
                ScoreInput(
                    clip["clip_id"], status="point_missing",
                    hold_reason="excluded_split_gap" if gap_before else inference["missing_reason"],
                )
            )
        for index, point in enumerate(local):
            locations.append((clip["id"], point["id"]))
            if gap_before and index == 0:
                timeline.append(ScoreInput(
                    point["match_point_key"] or clip["clip_id"],
                    status="point_missing",
                    hold_reason="excluded_split_gap",
                ))
                observations.append({})
                continue
            item, observed = _candidate_input(
                clip, point, pairs_by_clip[clip["id"]], config["observation_policy"],
                oracle=oracle,
            )
            observations.append(observed)
            timeline.append(item)
    if by_clip:
        raise ValueError("Auto score points must belong to the selected clips")
    initial_score = count_from_dict(summary["initial_score"])
    steps = reconstruct_score_candidates(
        match, timeline, initial_score=initial_score, team_a_court_side=initial_a_side,
        observation_policy=config["observation_policy"], limit=config["candidate_limit"],
    )
    states = [
        CandidateScoreState(step, evidence)
        for step, evidence in zip(steps, observations, strict=True)
    ]
    return AutoScoreLedger(
        {
            point_id: state
            for (_, point_id), state in zip(locations, states, strict=True)
            if point_id is not None
        },
        {
            clip_id: state
            for (clip_id, point_id), state in zip(locations, states, strict=True)
            if point_id is None
        },
    )


def score_columns(state: CandidateScoreState) -> dict[str, Any]:
    counts = {(edge.before.position.count, edge.after.position.count) for edge in state.step.transitions}
    before, after = next(iter(counts)) if len(counts) == 1 else (None, None)
    return {
        "score_status": "auto" if after is not None else "unknown",
        "score_source": AUTO_SCORE_SOURCE if after is not None else None,
        "score_before_json": count_to_dict(before) if before is not None else None,
        "score_after_json": count_to_dict(after) if after is not None else None,
    }


def _game_count_estimate(counts: set[CountPair]) -> dict[str, Any]:
    if not counts:
        return {"estimate_kind": "unavailable"}
    if len(counts) == 1:
        return {"estimate_kind": "reference", "value": list(next(iter(counts)))}
    a, b = zip(*counts, strict=True)
    return {
        "estimate_kind": "bounds",
        "lower_bound": [min(a), min(b)],
        "upper_bound": [max(a), max(b)],
    }


def score_evidence(state: CandidateScoreState) -> dict[str, Any]:
    step = state.step
    weights = _point_prediction_weights(step.transitions, state.observations)
    return {
        "source": AUTO_SCORE_SOURCE,
        "hold_reason": step.hold_reason,
        "observations": state.observations,
        "incoming_candidates": step.incoming,
        "matching_candidates": step.matching,
        "following_candidates": step.following,
        "game_counts": {
            "before": _game_count_estimate(
                {edge.before.position.count.games for edge in step.transitions}
            ),
            "after": _game_count_estimate(
                {edge.after.position.count.games for edge in step.transitions}
            ),
        },
        "transitions": [edge.to_record() for edge in step.transitions],
        **({"transition_weights": weights} if weights is not None else {}),
    }
