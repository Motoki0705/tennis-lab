"""Statistics populations over the supported annotated sequence transitions."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator
from dataclasses import replace

from src.tennis_scene.analytics.metrics import ScoreRateOutcome
from src.tennis_scene.analytics.statistics_attribution import Row, Tables, group_rows
from src.tennis_scene.analytics.statistics_inputs import CanonicalPoint
from src.tennis_scene.analytics.statistics_score_candidates import (
    RateUnit,
    opportunity_outcome,
)
from src.tennis_scene.analytics.statistics_scoring import opportunities_at
from src.tennis_scene.clip_studio.project import count_from_dict
from src.utils.tennis_rules import ScoringRules
from src.utils.tennis_scoring import ZERO, Side, other_side, require_side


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
        self, tables: Tables, points: tuple[CanonicalPoint, ...], rules: ScoringRules
    ):
        self.points = points
        self.rules = rules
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

    def _path_game_points(self, closing: Row) -> tuple[CanonicalPoint, ...]:
        """Collect the preceding point rows on every prefix of this closing edge."""
        pending = [closing]
        seen: set[int] = set()
        points: dict[int, CanonicalPoint] = {}
        while pending:
            edge = pending.pop()
            if edge["id"] in seen:
                continue
            seen.add(edge["id"])
            option = self.options[edge["option_id"]]
            if option["evidence"]["point"]:
                serves = option["evidence"]["serves"]
                if not serves:
                    return ()
                source = serves[0]["attempt"]["source_event_id"]
                point = self.by_opening.get((edge["clip_id"], f"event/{source}"))
                if point is None or point.id is None:
                    return ()
                points[point.id] = point
                if count_from_dict(edge["facts"]["score_before"]).points == ZERO:
                    continue
            pending.extend(
                self.incoming.get((edge["start_layer"], edge["before_state"]), ())
            )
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
            edges = [
                edge
                for choice in point.sequence["evidence"]["option_indices"]
                for edge in self.by_choice.get(choice, ())
            ]
            if point.id is None:
                yield point, RateUnit(None, hold_reason=point.reason)
            elif not game or any(edge["facts"].get("game_boundary") for edge in edges):
                yield (
                    point,
                    self._unit(point, edges, metric, subject_type, subject_id, game),
                )

    def _unit(
        self,
        point: CanonicalPoint,
        edges: list[Row],
        metric: str,
        subject_type: str,
        subject: str,
        game: bool,
    ) -> RateUnit:
        if not edges:
            return RateUnit(point.id, hold_reason="sequence_transitions_unavailable")
        outcomes: set[ScoreRateOutcome] = set()
        support: set[int] = set()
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
            if subject_type == "team":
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
                game_points = self._path_game_points(edge)
                if not game_points or (
                    subject_type == "pair"
                    and any(subject not in item.pairs for item in game_points)
                ):
                    return RateUnit(point.id, hold_reason="game_boundaries_unresolved")
                support.update(item.id for item in game_points if item.id is not None)
                role = (
                    server if metric == "game.service_win_rate" else other_side(server)
                )
                outcomes.add(
                    "outside" if side != role else "won" if side == winner else "lost"
                )
            else:
                outcomes.add(
                    opportunity_outcome(metric, side, server, winner, opportunity)
                )
        return RateUnit(point.id, frozenset(outcomes), point_ids=tuple(sorted(support)))
