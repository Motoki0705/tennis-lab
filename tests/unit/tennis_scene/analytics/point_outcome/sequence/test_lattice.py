from __future__ import annotations

from dataclasses import asdict
from math import log

import pytest

from src.tennis_scene.analytics.point_outcome.rules import (
    PointDecision,
    PointHypothesis,
)
from src.tennis_scene.analytics.point_outcome.sequence.lattice import (
    Arc,
    EvidenceCost,
    Lattice,
    reachability,
    weighted_paths,
)
from src.tennis_scene.analytics.point_outcome.sequence.selection import (
    most_likely_transitions,
)


def test_later_observation_eliminates_an_earlier_prefix() -> None:
    opening = (Arc(0, 1, 1, 0, EvidenceCost()), Arc(0, 2, 1, 1, EvidenceCost()))
    closing = (
        Arc(1, 3, 2, 2, EvidenceCost(rejected=1)),
        Arc(2, 3, 2, 3, EvidenceCost()),
    )
    lattice = Lattice((0,), (opening, closing, ()))
    result = reachability(lattice)
    assert result.rejected == 0
    assert result.through_windows(((0, 1), (1, 2)))[0] == opening
    assert result.connected == ((opening[1],), (closing[1],), ())
    assert reachability(lattice, rules_only=True).connected == lattice.layers


def test_viterbi_and_marginals_include_every_connected_alternative() -> None:
    direct = Arc(0, 2, 2, 0, EvidenceCost(local=log(3)))
    first = Arc(0, 1, 1, 1, EvidenceCost())
    second = Arc(1, 2, 2, 2, EvidenceCost())
    lattice = Lattice((0,), ((direct, first), (second,), ()))
    support = reachability(lattice)
    weighted = weighted_paths(lattice, support, players=1, repairs=1)
    # Two enumerated paths have weights 1/3 and 1. The direct arc consumes
    # both windows, so it has no separate contribution at the middle layer.
    assert weighted.best == ((0, first), (1, second))
    assert weighted.log_normalizer == pytest.approx(log(4 / 3))
    assert weighted.marginal[0] == pytest.approx((1 / 4, 3 / 4))
    assert weighted.marginal[1] == pytest.approx((3 / 4,))
    assert support.connected[0] == (direct, first)


def test_terminal_filter_precedes_minimizing_rejections_and_weighting() -> None:
    cheaper = Arc(0, 1, 1, 0, EvidenceCost())
    finished = Arc(0, 2, 1, 1, EvidenceCost(rejected=1))
    lattice = Lattice((0,), ((cheaper, finished), ()), frozenset({2}))
    support = reachability(lattice)
    assert support.rejected == 1
    assert support.prefix_endpoints[-1] == {2}
    assert support.connected == ((finished,), ())
    assert support.through_windows(((0, 1),)) == support.connected
    assert weighted_paths(lattice, support, players=1, repairs=1).best == (
        (0, finished),
    )


def test_held_outcome_evidence_changes_the_saved_path_without_rejecting_an_edge() -> (
    None
):
    decision = PointDecision(
        "serve",
        (
            PointHypothesis(-1, "double_fault", "fault", 0.2, ("line_margin",)),
            PointHypothesis(
                1, "net_error", "in", 0.5, ("covered_return", "terminal_net")
            ),
        ),
    )
    weaker = EvidenceCost(local=decision.ranking_penalty(-1, "fault"))
    stronger = EvidenceCost(local=decision.ranking_penalty(1, "in"))
    branch = (Arc(0, 1, 1, 0, weaker), Arc(0, 2, 1, 1, stronger))
    lattice = Lattice((0,), (branch, ()))
    assert reachability(lattice).connected[0] == branch
    rows = [
        {
            "id": i,
            "start_layer": 0,
            "stop_layer": arc.stop,
            "before_state": arc.before,
            "after_state": arc.after,
            "option_id": arc.choice,
            "evidence": {"cost": asdict(arc.cost)},
        }
        for i, arc in enumerate(branch, start=1)
    ]
    assert most_likely_transitions(rows) == [rows[1]]


@pytest.mark.parametrize("reverse", [False, True])
def test_equally_supported_paths_only_predict_where_they_agree(reverse: bool) -> None:
    layers = (
        (Arc(0, 1, 1, 0, EvidenceCost()), Arc(0, 2, 1, 1, EvidenceCost())),
        (Arc(1, 3, 2, 2, EvidenceCost()), Arc(2, 3, 2, 3, EvidenceCost())),
        (Arc(3, 4, 3, 4, EvidenceCost()),),
    )
    rows = [
        {
            "id": (10 - arc.choice) if reverse else arc.choice + 1,
            "start_layer": layer,
            "stop_layer": arc.stop,
            "before_state": arc.before,
            "after_state": arc.after,
            "option_id": arc.choice,
            "evidence": {"cost": asdict(arc.cost)},
        }
        for layer, transitions in enumerate(layers)
        for arc in transitions
    ]
    if reverse:
        rows.reverse()
    assert [row["option_id"] for row in most_likely_transitions(rows)] == [4]
    frozen = most_likely_transitions(rows, frozen_policy=True)
    assert [row["option_id"] for row in frozen] == ([1, 3, 4] if reverse else [0, 2, 4])
