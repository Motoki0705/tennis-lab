"""Statistics populations over the supported annotated sequence transitions."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import replace

from src.tennis_scene.analytics.facts.contracts import FactKind
from src.tennis_scene.analytics.facts.outcomes import SEQUENCE_POINTS
from src.tennis_scene.analytics.facts.statistics_reading import StatisticsReading
from src.tennis_scene.analytics.metrics import ScoreRateOutcome
from src.tennis_scene.analytics.statistics_attribution import (
    Row,
    Tables,
    group_rows,
    only_known,
)
from src.tennis_scene.analytics.statistics_estimates import (
    EstimatedInput,
    contact_estimates,
)
from src.tennis_scene.analytics.statistics_inputs import CanonicalPoint
from src.tennis_scene.analytics.statistics_path import StatisticsPath, path_estimate
from src.tennis_scene.analytics.statistics_score_candidates import (
    RateUnit,
    opportunity_outcome,
    player_score_unit,
)
from src.tennis_scene.analytics.statistics_scoring import (
    opportunities_at,
    single_server_player,
)
from src.tennis_scene.human_annotation.project import count_from_dict
from src.utils.tennis_rules import ScoringRules
from src.utils.tennis_scoring import ZERO, Side, other_side, require_side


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


def _estimated_deliveries(
    point: CanonicalPoint, serves: list[Row], estimates: list[EstimatedInput],
) -> list[Row]:
    """Use the same numbered, active contacts as the point and serve analysis."""
    by_source = {
        view.event["source_event_id"]: view for shot in point.shots for view in shot.views
        if view.role == "serve" and view.excluded is None and view.context_hold is None
    }
    result = []
    for delivery in serves:
        attempt = delivery["attempt"].copy()
        shot = by_source.get(attempt["source_event_id"])
        if shot is not None:
            estimates.extend(contact_estimates(shot.event))
            # An individual option may number a retry as a first serve even
            # when the shared attempt had no consensus number. Keep the order
            # used by the shot and point populations in that case.
            if shot.number_estimates or attempt["serve_number"] is None:
                number = (
                    shot.attempt["serve_number"] if shot.attempt is not None
                    else only_known(item.value for item in shot.number_estimates)
                )
                if number is not None:
                    attempt["serve_number"] = number
                    estimates.extend(shot.number_estimates)
                    estimates.append(EstimatedInput(
                        "ball_events", shot.id, "sequence_serve_number", "serve_number_or_result_unknown",
                        "clip_serve_order", number,
                    ))
            if shot.immediate in ("in", "fault") and (
                shot.immediate_estimates or (
                    attempt["result"] in (None, "unknown") and not attempt.get("inactive_outcome")
                )
            ):
                attempt["result"] = shot.immediate
                estimates.extend(shot.immediate_estimates)
        result.append({**delivery, "attempt": attempt})
    return result


def pair_point(point: CanonicalPoint, reading: StatisticsReading | None = None) -> CanonicalPoint:
    """Keep pair results in local labels unless the opening serve anchors both teams."""
    if point.sequence is None or not point.local or len(point.pairs) != 2:
        return point
    left, right = sorted(point.pairs)
    labels: dict[str, Side] = {left: "A", right: "B"}
    anchored = bool(point.identity_inputs("team_estimates"))
    if anchored:
        labels = {pair: team for pair, team in point.pairs.items() if team is not None}
    facts = point.sequence["facts"]
    adopted = ()
    if reading is None:
        winner, server = facts["winner_pair"]["confirmed"], facts["server_pair"]["confirmed"]
    else:
        winner_fact = reading.admission(FactKind.POINT_WINNER_PAIR, SEQUENCE_POINTS, point.sequence["id"])
        server_fact = reading.admission(FactKind.POINT_SERVER_PAIR, SEQUENCE_POINTS, point.sequence["id"])
        winner = winner_fact.value if winner_fact is not None else None
        server = server_fact.value if server_fact is not None else None
        adopted = tuple(row.original.id for row in (winner_fact, server_fact) if row is not None)
    inputs = point.path_inputs
    if point.selected is not None:
        inputs = {name: item for name, item in inputs.items() if name not in ("winner_team", "server_team")}
        edge = point.selected.transition
        first = next((shot for shot in point.shots if shot.exclusion is None), None)
        if server is None and first is not None:
            server = only_known(view.attribution.pair for view in first.views if view.excluded is None)
            if server in labels:
                inputs["server_team"] = EstimatedInput(
                    "ball_events", first.id, "server_pair", "server_unknown", "first_contact_side", server,
                )
        if winner is None and edge["facts"].get("winner_pair") in labels:
            winner = edge["facts"]["winner_pair"]
            inputs["winner_team"] = path_estimate(edge, "winner_pair", "winner_unknown")
        if winner is None and server in labels and point.winner is not None and point.server is not None:
            winner = server if point.winner == point.server else next(pair for pair in labels if pair != server)
            inputs["winner_team"] = EstimatedInput(
                "match_sequence_transitions", edge["id"], "winner_pair", "winner_unknown",
                "minimum_rejection_path", winner,
            )
    return replace(
        point,
        path_inputs=inputs,
        local=tuple(
            replace(
                view,
                row={**view.row, "ledger_fact_ids": (*view.row.get("ledger_fact_ids", ()), *adopted)}
                if reading is not None and reading.practical else view.row,
                pairs=labels,
                winner=labels.get(winner, view.winner if anchored else None),
                server=labels.get(server, view.server if anchored else None),
            )
            for view in point.local
        ),
    )


class SequenceRatePopulation:
    def __init__(
        self, tables: Tables, points: tuple[CanonicalPoint, ...], rules: ScoringRules,
        *, clip_subset: frozenset[int] | None = None,
        inactive_contacts: Mapping[tuple[int, str], EstimatedInput] | None = None,
        path: StatisticsPath | None = None,
        best_estimate: bool = False,
    ):
        self.best_estimate = best_estimate
        self.points = (
            points if clip_subset is None
            else tuple(point for point in points if point.clip_id in clip_subset)
        )
        self.clip_subset = clip_subset
        self.rules = rules
        transitions = tables["match_sequence_transitions"] if path is None else path.transitions
        self.selected_points = {
            point.selected.transition["id"]: point for point in points if point.selected is not None
        }
        if path is not None:
            # The first contact can settle an open server differently from the
            # selected score edge. All populations read the same private copy.
            transitions = [
                {**edge, "facts": {**edge["facts"], "server_team": server.value}}
                if (point := self.selected_points.get(edge["id"])) is not None
                and (server := point.path_inputs.get("server_team")) is not None else edge
                for edge in transitions
            ]
        self.options = {row["id"]: row for row in tables["match_sequence_options"]}
        # Sequence edges refer to the release event IDs, not database event IDs.
        # Keep the persisted projection intact for strict reads and evidence checks.
        self.omitted: dict[int, list[EstimatedInput]] = defaultdict(list)
        self.removed_numbers: dict[int, set[int]] = defaultdict(set)
        self.omitted_outcomes: dict[int, list[EstimatedInput]] = defaultdict(list)
        if inactive_contacts:
            for key, option in self.options.items():
                evidence = option["evidence"]
                active = []
                for delivery in evidence.get("serves", ()):
                    attempt = delivery["attempt"]
                    interval = inactive_contacts.get((option["clip_id"], attempt["source_event_id"]))
                    if interval is not None:
                        self.omitted[key].append(interval)
                        if attempt["serve_number"] is not None:
                            self.removed_numbers[key].add(attempt["serve_number"])
                        continue
                    outcome = attempt.get("outcome_event_id")
                    if outcome is not None and (interval := inactive_contacts.get((option["clip_id"], outcome))):
                        self.omitted_outcomes[key].append(interval)
                        # Only a fresh decision on active observations can replace this call.
                        delivery = {**delivery, "attempt": {**attempt, "result": "unknown", "inactive_outcome": True}}
                    active.append(delivery)
                if key in self.omitted or key in self.omitted_outcomes:
                    self.options[key] = {**option, "evidence": {**evidence, "serves": active}}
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

    def _memberships(
        self, point: CanonicalPoint, edges: list[Row], subject: str, *, returning: bool = False,
        service: bool = False,
    ) -> tuple[list[Row], tuple[EstimatedInput, ...]]:
        """Fill missing actors only. Keep each supported edge's score and winner."""
        if not self.best_estimate or subject == "team":
            return edges, ()
        result = []
        inputs: list[EstimatedInput] = []
        if subject == "pair":
            inputs.extend(point.identity_inputs("pair_estimates"))
        serve = next((shot for shot in point.shots if shot.role == "serve" and not shot.exclusion), None)
        field = "server_pair" if subject == "pair" else "receiver_player" if returning else "server_player"
        for edge in edges:
            facts = edge["facts"]
            rule = "diagonal_to_server" if field == "receiver_player" else "serve_contact_hitter"
            if subject == "pair" and facts.get("server_pair") is None:
                pair = only_known(
                    view.attribution.pair for view in serve.views if view.excluded is None
                ) if serve is not None else None
                if pair is not None and serve is not None:
                    inputs.extend(serve.estimates)
                    inputs.extend(serve.attribution_inputs("pair"))
                else:
                    rule = "serving_pair_in_point_roster"
                    pair = only_known(key for key, team in point.pairs.items() if team == facts["server_team"])
                    inputs.extend(point.identity_inputs("team_estimates"))
                if pair is not None and pair in point.pairs:
                    inputs.append(EstimatedInput(
                        "match_sequence_transitions", edge["id"], "facts/server_pair", "pair_participation_unknown",
                        "serving_pair_in_point_roster", pair,
                    ))
                    facts = {**facts, "server_pair": pair}
            elif subject == "player":
                evidence = point.identity_inputs("receiver_estimates" if returning else "server_estimates")
                if facts.get(field) is None and evidence:
                    player = (only_known(view.receiver_player for view in point.local)
                              if returning else point.server_identity[0])
                    if returning and facts.get("server_player") not in (None, point.server_identity[0]):
                        result.append(edge)
                        continue
                    if player is not None:
                        inputs.extend(evidence)
                        facts = {**facts, field: player}
                elif (
                    facts.get(field) is None and service and not returning and point.selected is not None
                    and serve is not None and serve.eligibility_reason is None and serve.player is not None
                ):
                    inputs.extend((*serve.estimates, *serve.attribution_inputs("player")))
                    facts = {**facts, field: serve.player}
            if service and point.selected is not None and edge["facts"].get(field) is None and facts.get(field) is not None:
                inputs.append(EstimatedInput(
                    "match_sequence_transitions", edge["id"], f"service/{field}",
                    "sequence_service_attribution_unknown", rule, facts[field],
                ))
            result.append({**edge, "facts": facts})
        return result, tuple(inputs)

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
            projected = self.selected_points.get(edge["id"])
            if projected is not None and projected.id is not None:
                points[projected.id] = projected
                continue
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
                inputs: tuple[EstimatedInput, ...] = ()
                if subject_type == "pair" or (subject_type == "player" and not game):
                    edges, inputs = self._memberships(point, edges, subject_type)
                unit = self._unit(point, edges, metric, subject_type, subject_id, game, game_edges)
                if inputs:
                    unit = replace(unit, estimates=(*unit.estimates, *inputs))
                if game:
                    game_inputs = [
                        item for path in game_edges.values() for edge in path
                        for item in self.omitted.get(edge["option_id"], ())
                    ]
                    for path in game_edges.values():
                        for edge in path:
                            step = self.selected_points.get(edge["id"])
                            if step is not None and step.sequence is not None:
                                game_inputs.extend(step.path_estimates("score_before"))
                                if step.sequence["facts"]["game_boundary"]["confirmed"] is None:
                                    game_inputs.append(path_estimate(edge, "game_boundary", "game_boundaries_unresolved"))
                    if game_inputs:
                        unit = replace(unit, estimates=(*unit.estimates, *game_inputs))
                yield point, unit
            elif point.selected is not None and point.sequence["facts"]["game_boundary"]["confirmed"] is None:
                # The selected point does not close a game. With an incomplete
                # final game there is no later closing unit to carry this choice.
                boundary = path_estimate(point.selected.transition, "game_boundary", "game_boundaries_unresolved")
                yield point, RateUnit(point.id, frozenset({"outside"}), estimates=(boundary,))

    def _point_edges(self, projection: Row) -> list[Row]:
        return [
            edge
            for choice in projection["evidence"]["option_indices"]
            for edge in self.by_choice.get(choice, ())
        ]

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
                edges = self._point_edges(point.sequence)
                edges, inputs = self._memberships(
                    point, edges, subject_type, returning=metric == "return.point_win_rate", service=True,
                )
                unit = self._service_unit(point, edges, metric, subject_type, subject)
                if inputs:
                    unit = replace(unit, estimates=(*unit.estimates, *inputs))
                if self.omitted:
                    unit = replace(unit, estimates=unit.estimates + tuple(
                        item for edge in edges for item in self.omitted.get(edge["option_id"], ())
                    ))
                yield point, unit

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
        estimates: list[EstimatedInput] = []
        role_observed = False
        for edge in edges:
            option_id = edge["option_id"]
            serves = self.options[option_id]["evidence"]["serves"]
            if not serves and option_id in self.omitted:
                outcomes.add("outside")
                role_observed = True
                continue
            facts = edge["facts"]
            member = _service_membership(
                point, facts, subject_type, subject, returning=returning
            )
            if member is not None:
                role_observed = True
            if member is False:
                outcomes.add("outside")
                continue
            if metric not in ("serve.point_win_rate", "return.point_win_rate"):
                estimates.extend(self.omitted_outcomes.get(option_id, ()))
                if point.selected is not None:
                    serves = _estimated_deliveries(point, serves, estimates)
                if option_id in self.omitted:
                    missing = self.removed_numbers[option_id] - {s["attempt"]["serve_number"] for s in serves}
                    if (2 if metric == "serve.second_point_win_rate" else 1) in missing:
                        outcomes.add("outside")
                        continue
            outcome: ScoreRateOutcome = (
                "won"
                if (facts["winner_team"] == facts["server_team"]) != returning
                else "lost"
            )
            candidate = _service_outcomes(metric, outcome, serves)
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
                point.id, hold_reason="sequence_service_attribution_unknown", estimates=tuple(estimates),
            )
        if not outcomes:
            return RateUnit(point.id, hold_reason="serve_number_or_result_unknown", estimates=tuple(estimates))
        return RateUnit(point.id, frozenset(outcomes | incomplete), estimates=tuple(estimates))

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
        opening: CanonicalPoint | None = None
        first_layer: int | None = None
        pair_inputs: list[EstimatedInput] = []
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
                if self.best_estimate and subject_type == "player":
                    for step in path:
                        if first_layer is not None and first_layer <= step["start_layer"]:
                            continue
                        if count_from_dict(step["facts"]["score_before"]).points == ZERO:
                            [opening] = self._path_game_points([step])
                            first_layer = step["start_layer"]
                if subject_type == "pair":
                    pair_inputs.extend(
                        item for member in game_points for item in member.identity_inputs("pair_estimates")
                    )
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
                point.id, subject, outcomes, choices, point_ids=point_ids, game=game, opening=opening,
            )
        return RateUnit(point.id, frozenset(outcomes), point_ids=point_ids, estimates=tuple(pair_inputs))
