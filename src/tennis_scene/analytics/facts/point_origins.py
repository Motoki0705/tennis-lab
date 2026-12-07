"""Trace point and serve holds to saved local rules and legal score transitions."""

from __future__ import annotations

from collections.abc import Sequence
from math import isclose

from src.tennis_scene.analytics.events import REFINED_SOURCE
from src.tennis_scene.analytics.export import Record
from src.tennis_scene.analytics.facts.auto_path import SelectedAutoPoint
from src.tennis_scene.analytics.facts.context import Projection
from src.tennis_scene.analytics.facts.contracts import (
    FactKind,
    FactRecord,
    HoldOrigin,
    PredictionSelection,
)
from src.tennis_scene.analytics.facts.score_points import (
    SCORE_CHAIN_INTERRUPTED,
    SEQUENCE_POINTS,
    ScorePoints,
)
from src.tennis_scene.analytics.facts.sequence_path import SequencePaths
from src.tennis_scene.analytics.point_outcome.auto_point import OUTCOME_COLUMNS
from src.tennis_scene.analytics.point_outcome.auto_score import SCORE_EVIDENCE
from src.tennis_scene.analytics.point_outcome.rules import (
    SERVE_LEAD_IN_S,
    SERVE_RESTART_GAP_S,
)
from src.tennis_scene.analytics.point_outcome.score_candidates import (
    MAX_SCORE_CANDIDATES,
    SCORE_TIE_ABS_TOLERANCE,
)
from src.tennis_scene.analytics.point_outcome.sequence.lattice import (
    PATH_TIE_ABS_TOLERANCE,
)
from src.tennis_scene.analytics.point_outcome.sequence.selection import (
    PLAYER_WEIGHT,
    REPAIR_WEIGHT,
)
from src.tennis_scene.analytics.point_outcome.sequence_settings import (
    ONE_POINT_PER_CLIP_INFEASIBLE,
)

_POINT_FACTS = frozenset(
    (
        FactKind.POINT_CORRESPONDENCE,
        FactKind.POINT_SERVER_TEAM,
        FactKind.POINT_SERVER_PLAYER,
        FactKind.POINT_SERVER_PAIR,
        FactKind.POINT_WINNER,
        FactKind.POINT_WINNER_PAIR,
        FactKind.TERMINAL_CAUSE,
        FactKind.SCORE_BEFORE,
        FactKind.SCORE_AFTER,
        FactKind.SERVE_RESULT,
        FactKind.SERVE_NUMBER,
        FactKind.SERVE_REPLAY_INDEX,
    )
)
_SCORE_FACTS = (FactKind.SCORE_BEFORE, FactKind.SCORE_AFTER)
_RAW_SOURCES = frozenset(("points", SEQUENCE_POINTS, "serve_attempts"))
_TRANSITION_FIELDS = (
    "winner_team",
    "winner_pair",
    "score_before",
    "score_after",
    "server_team",
    "server_pair",
    "server_player",
    "terminal_cause",
)


def _local_status(outcomes: Sequence[Record | None]) -> bool | None:
    if not outcomes or any(outcome is None for outcome in outcomes):
        return None
    sides = {outcome.get("winner_side") for outcome in outcomes if outcome is not None}
    return len(sides) == 1 and None not in sides


def _local_reasons(outcomes: Sequence[Record | None], fact: FactRecord) -> set[str]:
    reasons = set()
    for outcome in outcomes:
        if outcome is None:
            continue
        if reason := outcome.get("hold_reason"):
            reasons.add(reason)
        if fact.kind == FactKind.TERMINAL_CAUSE and (
            reason := outcome.get("cause_hold_reason")
        ):
            reasons.add(reason)
        if fact.kind in (FactKind.SERVE_NUMBER, FactKind.SERVE_RESULT):
            reasons.update(
                trial["hold_reason"]
                for trial in outcome.get("serve_attempts", ())
                if trial.get("source_event_id") == fact.subject.source_event_id
                and trial.get("hold_reason")
            )
    return reasons


def _selection(
    fact: FactRecord, ranking: Record, local: Record | None = None
) -> PredictionSelection | None:
    if fact.kind == FactKind.TERMINAL_CAUSE and local is not None:
        hypotheses = (local.get("decision") or {}).get("hypotheses", ())
        if hypotheses and (
            fact.prediction is None or "/hypotheses/" in fact.prediction.source.field
        ):
            weights = [row["weight"] for row in hypotheses]
            peak = max(weights)
            tied = (
                sum(
                    isclose(weight, peak, rel_tol=0, abs_tol=SCORE_TIE_ABS_TOLERANCE)
                    for weight in weights
                )
                > 1
            )
            return PredictionSelection("highest_weight_terminal_cause", tied)
    if (fact.metadata or {}).get("prediction_path") or (
        fact.prediction is None and len(fact.candidates) > 1 and ranking.get("tied")
    ):
        return PredictionSelection(ranking["method"], ranking["tied"])
    return None


class PointOrigins:
    def __init__(
        self,
        projection: Projection,
        paths: SequencePaths,
        auto: dict[int, SelectedAutoPoint],
    ) -> None:
        tables = projection.tables
        self.projection = projection
        self.points = ScorePoints(tables)
        self.auto_stops = self.points.auto_stops(projection.clips)
        self.paths = paths
        self.auto_paths = auto
        self.runs = {row["id"]: row for row in tables.get("match_sequence_runs", ())}
        self.options = {
            (row["sequence_run_id"], row["option_index"]): row
            for row in tables.get("match_sequence_options", ())
        }
        self.predictions = {
            row["id"]: row for row in tables.get("point_outcome_predictions", ())
        }
        self.streams = {row["id"]: row for row in tables.get("event_streams", ())}
        self.attempts = {row["id"]: row for row in tables.get("serve_attempts", ())}
        self.contexts: dict[tuple[str, int], Record] = {}

    def _sequence(self, row: Record) -> Record:
        run_id = row["sequence_run_id"]
        evidence = row["evidence"]
        option_indices = evidence.get("option_indices", ())
        options = [
            self.options[run_id, index]
            for index in option_indices
            if (run_id, index) in self.options
        ]
        transitions = sorted(
            (
                edge
                for option in options
                for edge in self.paths.transitions.get(option["id"], ())
            ),
            key=lambda edge: edge["id"],
        )
        optimal = [
            edge["id"] for edge in transitions if edge["id"] in self.paths.optimal_ids
        ]
        selected = self.paths.selected.get(row["id"])
        clip = self.projection.clips[row["clip_id"]]
        return {
            "point_ref": f"{SEQUENCE_POINTS}/{row['id']}",
            "same_point": evidence["same_point"],
            "sequence_hold_reason": evidence.get("hold_reason"),
            "member_source_event_ids": evidence.get("member_source_event_ids"),
            "fps": clip.get("fps"),
            "unlabelable_intervals": clip.get("metadata_json", {}).get(
                "unlabelable_intervals"
            ),
            "option_indices": option_indices,
            "options": [
                {
                    "id": option["id"],
                    "index": option["option_index"],
                    **{
                        key: option.get(key)
                        for key in ("start_frame", "stop_frame", "status")
                    },
                    **{
                        key: option["evidence"][key]
                        for key in (
                            "reason",
                            "latent",
                            "player_holds",
                            "source_event_ids",
                            "contact_timing",
                            "observation_window",
                            "serves",
                            "local_outcome",
                        )
                        if key in option["evidence"]
                    },
                }
                for option in options
            ],
            "transitions": [
                {
                    "id": edge["id"],
                    "option_id": edge["option_id"],
                    "start_layer": edge["start_layer"],
                    "stop_layer": edge["stop_layer"],
                    "before_state": edge["before_state"],
                    "after_state": edge["after_state"],
                    **{name: edge["facts"].get(name) for name in _TRANSITION_FIELDS},
                    "cost": edge["evidence"]["cost"],
                }
                for edge in transitions
            ],
            "ranking": {
                "method": "frozen_maximum_weight_path"
                if self.projection.frozen_policy
                else "most_likely_path",
                "tied": any(edge not in self.paths.shared_ids for edge in optimal),
                "optimal_transition_ids": optimal,
                "selected_transition_id": selected.transition["id"]
                if selected is not None
                else None,
            },
        }

    def _auto(self, row: Record) -> Record:
        point = row["evidence_json"]
        score = point[SCORE_EVIDENCE]
        version = self.predictions.get(row.get("outcome_prediction_id"))
        local = None
        settings = None
        refinement = None
        if version is not None:
            evidence = version["evidence_json"]
            provenance = version["provenance_json"]
            local = {name: version.get(name) for name in OUTCOME_COLUMNS}
            local.update(evidence)
            settings = {
                name: value
                for name, value in provenance.items()
                if name
                in (
                    "boundaries",
                    "one_point_per_clip",
                    "opening_gap_s",
                    "line_guard_m",
                    "landing_evidence",
                    "coverage",
                    "contact_time_guard_frames",
                    "net_plane_guard_m",
                    "serve_lead_in_s",
                    "restart_gap_s",
                    "point_event_settings",
                )
            }
            if provenance.get("stream_producer") == REFINED_SOURCE:
                stream = self.streams[version["event_stream_id"]]
                refinement = {
                    "producer": provenance["stream_producer"],
                    "producer_version": provenance["stream_producer_version"],
                    "unconfirmed_windows": provenance["unconfirmed_refinement"],
                    "guards": stream["provenance_json"]["configuration"]["guards"],
                }
        elif "hold_reason" in point:
            local = {
                **point,
                "terminal_cause": row["terminal_cause"],
                "decision": point.get("point_decision"),
            }
            local.pop(SCORE_EVIDENCE)
        selected = self.auto_paths.get(row["id"])
        transitions = score.get("transitions", ())
        weights = score.get("transition_weights")
        return {
            "point_ref": f"points/{row['id']}",
            "score_status": row.get("score_status"),
            "segment": point.get("segment"),
            "local_outcome": local,
            "local_rule_version": version["estimator_version"]
            if version is not None
            else None,
            "local_settings": settings,
            **({"contact_refinement": refinement} if refinement is not None else {}),
            "score_observations": score.get("observations"),
            "score_hold_reason": score.get("hold_reason"),
            "candidate_counts": {
                name: score.get(f"{name}_candidates")
                for name in ("incoming", "matching", "following")
            },
            "transitions": [
                {
                    "index": index,
                    **edge,
                    "weight": weights[index] if weights is not None else None,
                }
                for index, edge in enumerate(transitions)
            ],
            "ranking": {
                "method": (
                    "observation_weighted"
                    if selected.observation_weighted
                    else "persisted_order"
                )
                if selected is not None
                else None,
                "tied": selected.tied if selected is not None else None,
                "selected_transition_indices": [i for i, _ in selected.transitions]
                if selected is not None
                else [],
            },
        }

    def for_fact(self, fact: FactRecord, reason: str) -> HoldOrigin | None:
        if fact.kind not in _POINT_FACTS or fact.source.table not in _RAW_SOURCES:
            return None
        key = self.points.key(fact)
        if key is None:
            return None
        table, row_id = key
        is_sequence = table == SEQUENCE_POINTS
        row = self.points.sequence[row_id] if is_sequence else self.points.auto[row_id]
        if key not in self.contexts:
            self.contexts[key] = self._sequence(row) if is_sequence else self._auto(row)
        context = self.contexts[key]
        outcomes = (
            [option.get("local_outcome") for option in context["options"]]
            if is_sequence
            else [context["local_outcome"]]
        )
        local_status = _local_status(outcomes)
        upstream = _local_reasons(outcomes, fact)
        if is_sequence:
            settings = self.runs.get(row["sequence_run_id"], {}).get("settings", {})
            thresholds = {
                **settings.get("sequence_rule_settings", {}),
                "max_distinct_values": 1,
                "requires_same_point": True,
                "path_player_weight": PLAYER_WEIGHT,
                "path_repair_weight": REPAIR_WEIGHT,
                "tie_abs_tolerance": PATH_TIE_ABS_TOLERANCE,
            }
            stage = "match_sequence"
            winner = row["facts"].get("winner_team", {}).get("confirmed")
            if context["sequence_hold_reason"] == ONE_POINT_PER_CLIP_INFEASIBLE:
                upstream = {ONE_POINT_PER_CLIP_INFEASIBLE}
        else:
            thresholds = {
                "max_score_candidates": MAX_SCORE_CANDIDATES,
                "tie_abs_tolerance": SCORE_TIE_ABS_TOLERANCE,
                **{
                    name: value
                    for name, value in (context["local_settings"] or {}).items()
                    if name.endswith(("_m", "_s", "_frames"))
                },
            }
            stage = "auto_score" if fact.kind in _SCORE_FACTS else "clip_point_outcome"
            winner = row["winner_team"]
            if fact.kind in (FactKind.POINT_SERVER_TEAM, FactKind.POINT_WINNER):
                role = "server" if fact.kind == FactKind.POINT_SERVER_TEAM else "winner"
                context = {
                    **context,
                    "role_evidence": {
                        key: row["evidence_json"].get(f"{role}_{key}")
                        for key in (
                            "side",
                            "frame",
                            "pair_assignment_id",
                            "team_missing_reason",
                        )
                    },
                }
                if reason in (
                    "court_pair_unresolved",
                    "scoring_team_unresolved",
                    "court_side_team_conflict",
                ):
                    stage = "court_side_to_team"
                    thresholds["required_covering_pairs"] = 1
                # The saved role mapping is independent of a terminal call in the clip.
                if (
                    role_reason := context["role_evidence"]["team_missing_reason"]
                ) and (role == "server" or role_reason != "court_side_undecided"):
                    upstream = {role_reason}
            if fact.kind in _SCORE_FACTS and (
                score_reason := context["score_hold_reason"]
            ):
                if score_reason == SCORE_CHAIN_INTERRUPTED:
                    upstream.clear()
                    if (stop := self.auto_stops.get(row_id)) is not None:
                        context = {**context, "score_stop": stop}
                else:
                    upstream = {score_reason}
        if any(outcome is not None for outcome in outcomes):
            thresholds.setdefault("serve_lead_in_s", SERVE_LEAD_IN_S)
            if not is_sequence:
                thresholds.setdefault("restart_gap_s", SERVE_RESTART_GAP_S)
        propagated = bool(
            fact.kind in _SCORE_FACTS
            and local_status
            and winner in ("A", "B")
            and (
                context["transitions"]
                or context.get("score_hold_reason") == SCORE_CHAIN_INTERRUPTED
            )
            and not upstream
        )
        if (
            context.get("score_hold_reason") == SCORE_CHAIN_INTERRUPTED
            and fact.kind in _SCORE_FACTS
        ):
            upstream.add(
                context.get("score_stop", {}).get(
                    "hold_reason", SCORE_CHAIN_INTERRUPTED
                )
            )
        if propagated:
            upstream.add("score_uncertainty_propagated")
        if not upstream:
            if local_status is None and not any(
                outcome is not None for outcome in outcomes
            ):
                upstream.add("local_outcome_unobserved")
            else:
                upstream.add(reason)
        attempt = (
            self.attempts.get(fact.source.row_id)
            if fact.source.table == "serve_attempts"
            else None
        )
        observations = {
            **context,
            "local_winner_resolved": local_status,
            "sequence_propagated_only": propagated,
        }
        if attempt is not None:
            observations["attempt"] = {
                key: attempt.get(key)
                for key in (
                    "attempt_index",
                    "serve_number",
                    "result",
                    "replay_index",
                    "evidence_json",
                )
            }
        if fact.kind in (FactKind.SERVE_NUMBER, FactKind.SERVE_RESULT) and is_sequence:
            observations["attempt_projection"] = row["attempts"].get(
                fact.subject.source_event_id
            )
        return HoldOrigin(
            stage,
            reason,
            thresholds,
            observations,
            tuple(sorted(upstream)),
            _selection(
                fact, context["ranking"], outcomes[0] if not is_sequence else None
            ),
        )
