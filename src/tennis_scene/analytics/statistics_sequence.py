"""Statistics populations over the supported annotated sequence transitions."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import replace

from src.tennis_scene.analytics.metrics import ScoreRateOutcome
from src.tennis_scene.analytics.point_outcome.sequence.lattice import (
    Arc,
    EvidenceCost,
    Lattice,
    reachability,
    weighted_paths,
)
from src.tennis_scene.analytics.statistics_attribution import Row, Tables, group_rows
from src.tennis_scene.analytics.statistics_inputs import CanonicalPoint
from src.tennis_scene.analytics.statistics_score_candidates import (
    RateUnit,
    opportunity_outcome,
    player_score_unit,
)
from src.tennis_scene.analytics.statistics_scoring import (
    opportunities_at,
    single_server_player,
)
from src.tennis_scene.clip_studio.project import count_from_dict
from src.utils.tennis_rules import ScoringRules
from src.utils.tennis_scoring import ZERO, Side, other_side, require_side


def most_likely_transitions(transitions: list[Row]) -> list[Row]:
    """Choose a connected Viterbi path through the stored minimum-rejection edges."""
    if not transitions:
        return []
    layers: list[list[Arc]] = [[] for _ in range(1 + max(row["stop_layer"] for row in transitions))]
    rows: dict[tuple[int, Arc], Row] = {}
    # Ingest saves arcs in graph order. Keep that order for equal-weight paths.
    for row in sorted(transitions, key=lambda item: item["id"]):
        cost = row["evidence"]["cost"]
        arc = Arc(
            row["before_state"], row["after_state"], row["stop_layer"], row["option_id"],
            EvidenceCost(**{**cost, "shared": tuple(tuple(pair) for pair in cost["shared"])}),
        )
        start = row["start_layer"]
        layers[start].append(arc)
        rows[start, arc] = row
    lattice = Lattice(
        tuple(sorted({arc.before for arc in layers[0]})),
        tuple(tuple(layer) for layer in layers),
    )
    # The post-review match-sequence weights are fixed for practical.v1.
    path = weighted_paths(lattice, reachability(lattice), players=0.5, repairs=2.0)
    return [rows[edge] for edge in path.best]


def _service_membership(
    point: CanonicalPoint,
    facts: Row,
    subject_type: str,
    subject: str,
    *,
    returning: bool,
) -> bool | None:
    server: Side = require_side(facts["server_team"], "sequence server")
    if subject_type == "team":
        role: str = other_side(server) if returning else server
        return subject == role
    if subject_type == "pair":
        pair: str | None = facts.get("server_pair")
        if (
            len(point.pairs) != 2
            or subject not in point.pairs
            or pair not in point.pairs
        ):
            return None
        return (subject != pair) if returning else (subject == pair)
    player: str | None = facts.get("receiver_player" if returning else "server_player")
    return None if player is None else subject == player


def _service_outcomes(
    metric: str,
    outcome: ScoreRateOutcome,
    serves: list[Row],
) -> set[ScoreRateOutcome]:
    if metric in ("serve.point_win_rate", "return.point_win_rate"):
        return {outcome}
    attempts = [row["attempt"] for row in serves]
    second_observed = any(attempt["serve_number"] == 2 for attempt in attempts)
    if second_observed:
        if metric == "serve.second_point_win_rate":
            return {outcome}
        if metric == "serve.first_point_win_rate":
            return {"outside"}
    results = {
        attempt["result"]
        for attempt in attempts
        if attempt["serve_number"] == 1 and attempt["result"] in ("in", "fault")
    }
    outcomes: set[ScoreRateOutcome] = set()
    for result in results:
        if metric == "serve.first_in_rate":
            outcomes.add("won" if result == "in" else "lost")
        else:
            eligible = "fault" if metric == "serve.second_point_win_rate" else "in"
            outcomes.add(outcome if result == eligible else "outside")
    return outcomes


def pair_point(point: CanonicalPoint) -> CanonicalPoint:
    """Use two local labels for resolved pairs without assigning absolute teams."""
    if point.sequence is None or not point.local or len(point.pairs) != 2:
        return point
    left, right = sorted(point.pairs)
    labels: dict[str, Side] = {left: "A", right: "B"}
    facts = point.sequence["facts"]
    return replace(
        point,
        local=tuple(
            replace(
                view,
                pairs=labels,
                winner=labels.get(facts["winner_pair"]["confirmed"]),
                server=labels.get(facts["server_pair"]["confirmed"]),
            )
            for view in point.local
        ),
    )


class SequenceRatePopulation:
    def __init__(
        self, tables: Tables, points: tuple[CanonicalPoint, ...], rules: ScoringRules,
        *, clip_subset: frozenset[int] | None = None,
        transitions: list[Row] | None = None,
    ):
        self.points = (
            points if clip_subset is None
            else tuple(point for point in points if point.clip_id in clip_subset)
        )
        self.clip_subset = clip_subset
        self.rules = rules
        if transitions is None:
            transitions = tables["match_sequence_transitions"]
        self.options = {row["id"]: row for row in tables["match_sequence_options"]}
        self.by_choice = {
            option["option_index"]: rows
            for option_id, rows in group_rows(transitions, "option_id").items()
            if (option := self.options[option_id]) is not None
        }
        self.incoming: dict[tuple[int, int], list[Row]] = defaultdict(list)
        for row in transitions:
            self.incoming[row["stop_layer"], row["after_state"]].append(row)
        self.by_opening = {
            (point.clip_id, point.sequence["projection_key"]): point
            for point in points
            if point.sequence is not None and point.id is not None
        }

    def _path_game_edges(self, closing: Row) -> list[Row]:
        """Collect the scoring edges on every path to the end of this game."""
        pending = [closing]
        seen: set[int] = set()
        scoring = []
        while pending:
            edge = pending.pop()
            if edge["id"] in seen:
                continue
            seen.add(edge["id"])
            option = self.options[edge["option_id"]]
            if option["evidence"]["point"]:
                scoring.append(edge)
                if count_from_dict(edge["facts"]["score_before"]).points == ZERO:
                    continue
            pending.extend(
                self.incoming.get((edge["start_layer"], edge["before_state"]), ())
            )
        return scoring

    def _path_game_points(self, edges: Sequence[Row]) -> tuple[CanonicalPoint, ...]:
        points: dict[int, CanonicalPoint] = {}
        for edge in edges:
            serves = self.options[edge["option_id"]]["evidence"]["serves"]
            if not serves:
                return ()
            source = serves[0]["attempt"]["source_event_id"]
            point = self.by_opening.get((edge["clip_id"], f"event/{source}"))
            if point is None or point.id is None:
                return ()
            points[point.id] = point
        return tuple(points[key] for key in sorted(points))

    def units(
        self,
        metric: str,
        subject_type: str,
        subject_id: str,
    ) -> Iterator[tuple[CanonicalPoint, RateUnit]]:
        game = metric.startswith("game.")
        for point in self.points:
            assert point.sequence is not None
            edges = self._point_edges(point.sequence)
            if point.id is None:
                yield point, RateUnit(None, hold_reason=point.reason)
            elif not game or any(edge["facts"].get("game_boundary") for edge in edges):
                game_edges = {
                    edge["id"]: self._path_game_edges(edge)
                    for edge in edges
                    if game and edge["facts"].get("game_boundary")
                }
                subset = self.clip_subset
                if subset is not None and any(
                    step["clip_id"] not in subset
                    for path in game_edges.values() for step in path
                ):
                    continue
                yield (
                    point,
                    self._unit(point, edges, metric, subject_type, subject_id, game, game_edges),
                )

    def _point_edges(self, projection: Row) -> list[Row]:
        return [
            edge
            for choice in projection["evidence"]["option_indices"]
            for edge in self.by_choice.get(choice, ())
        ]

    def point_facts(self, point: CanonicalPoint) -> Row | None:
        """Read the facts of a matched point from this population's single path."""
        if point.sequence is not None:
            edges = self._point_edges(point.sequence)
            if len(edges) == 1:
                facts: Row = edges[0]["facts"]
                return facts
        return None

    def service_units(
        self,
        metric: str,
        subject_type: str,
        subject: str,
    ) -> Iterator[tuple[CanonicalPoint, RateUnit]]:
        """Keep the role, attempt and winner from the same supported edge."""
        for point in self.points:
            assert point.sequence is not None
            if point.id is None:
                yield point, RateUnit(None, hold_reason=point.reason)
            else:
                yield (
                    point,
                    self._service_unit(
                        point,
                        self._point_edges(point.sequence),
                        metric,
                        subject_type,
                        subject,
                    ),
                )

    def _service_unit(
        self,
        point: CanonicalPoint,
        edges: list[Row],
        metric: str,
        subject_type: str,
        subject: str,
    ) -> RateUnit:
        if not edges:
            return RateUnit(point.id, hold_reason="sequence_transitions_unavailable")
        returning = metric == "return.point_win_rate"
        outcomes: set[ScoreRateOutcome] = set()
        incomplete: set[ScoreRateOutcome] = set()
        role_observed = False
        for edge in edges:
            facts = edge["facts"]
            member = _service_membership(
                point, facts, subject_type, subject, returning=returning
            )
            if member is not None:
                role_observed = True
            if member is False:
                outcomes.add("outside")
                continue
            outcome: ScoreRateOutcome = (
                "won"
                if (facts["winner_team"] == facts["server_team"]) != returning
                else "lost"
            )
            candidate = _service_outcomes(
                metric,
                outcome,
                self.options[edge["option_id"]]["evidence"]["serves"],
            )
            if not candidate:
                incomplete.update(("outside", outcome))
                if metric == "serve.first_in_rate":
                    incomplete.update(("lost", "won"))
            elif member is None:
                incomplete.update(candidate | {"outside"})
            else:
                outcomes.update(candidate)
        if not role_observed:
            return RateUnit(
                point.id, hold_reason="sequence_service_attribution_unknown"
            )
        if not outcomes:
            return RateUnit(point.id, hold_reason="serve_number_or_result_unknown")
        return RateUnit(point.id, frozenset(outcomes | incomplete))

    def _unit(
        self,
        point: CanonicalPoint,
        edges: list[Row],
        metric: str,
        subject_type: str,
        subject: str,
        game: bool,
        game_edges: dict[int, list[Row]],
    ) -> RateUnit:
        if not edges:
            return RateUnit(point.id, hold_reason="sequence_transitions_unavailable")
        outcomes: set[ScoreRateOutcome] = set()
        support: set[int] = set()
        choices: list[tuple[str | None, ScoreRateOutcome]] = []
        for edge in edges:
            facts = edge["facts"]
            server = require_side(facts["server_team"], "sequence server")
            winner = require_side(facts["winner_team"], "sequence winner")
            opportunity = opportunities_at(
                self.rules, count_from_dict(facts["score_before"]), server
            )
            if game and (not facts["game_boundary"] or not opportunity.regular_game):
                outcomes.add("outside")
                continue
            if subject_type == "player":
                if not game and opportunity.break_point is None:
                    outcomes.add("outside")
                    continue
                side = server
            elif subject_type == "team":
                side = require_side(subject, "statistics team")
            elif (
                len(point.pairs) == 2
                and subject in point.pairs
                and facts.get("server_pair") in point.pairs
            ):
                side = server if facts["server_pair"] == subject else other_side(server)
            else:
                return RateUnit(point.id, hold_reason="pair_participation_unknown")
            if game:
                path = game_edges[edge["id"]]
                game_points = self._path_game_points(path)
                if not game_points or (
                    subject_type == "pair"
                    and any(subject not in item.pairs for item in game_points)
                ):
                    return RateUnit(point.id, hold_reason="game_boundaries_unresolved")
                support.update(item.id for item in game_points if item.id is not None)
                role = (
                    server if metric == "game.service_win_rate" else other_side(server)
                )
                result: ScoreRateOutcome = "outside" if side != role else "won" if side == winner else "lost"
            else:
                result = opportunity_outcome(metric, side, server, winner, opportunity)
            if subject_type == "player":
                identified = single_server_player(
                    step["facts"].get("server_player") for step in path
                ) if game else facts.get("server_player")
                choices.append((identified, result))
            else:
                outcomes.add(result)
        point_ids = tuple(sorted(support))
        if subject_type == "player":
            return player_score_unit(
                point.id, subject, outcomes, choices, point_ids=point_ids, game=game,
            )
        return RateUnit(point.id, frozenset(outcomes), point_ids=point_ids)
