from __future__ import annotations

import pytest

from src.tennis_scene.analytics.point_outcome.sequence.lattice import (
    Arc,
    EvidenceCost,
    Lattice,
    reachability,
)
from src.tennis_scene.analytics.point_outcome.sequence.rejection_budget import (
    budgeted_lattice,
)


def _enumerate(lattice: Lattice) -> dict[tuple[int, ...], int]:
    paths: dict[tuple[int, ...], int] = {}

    def visit(layer: int, state: int, choices: tuple[int, ...], cost: int) -> None:
        if layer == len(lattice.layers) - 1:
            if lattice.allowed_final is None or state in lattice.allowed_final:
                paths[choices] = cost
            return
        for arc in lattice.layers[layer]:
            if arc.before == state:
                visit(
                    arc.stop,
                    arc.after,
                    (*choices, arc.choice),
                    cost + arc.cost.rejected,
                )

    for state in lattice.initial:
        visit(0, state, (), 0)
    return paths


@pytest.mark.parametrize("allowed", [None, frozenset({5})])
def test_budgeted_lattice_matches_complete_path_enumeration(
    allowed: frozenset[int] | None,
) -> None:
    lattice = Lattice(
        (0, 1),
        (
            (
                Arc(0, 2, 1, 0, EvidenceCost()),
                Arc(0, 2, 1, 1, EvidenceCost(rejected=1)),
                Arc(1, 2, 1, 2, EvidenceCost(rejected=1)),
                Arc(0, 4, 2, 3, EvidenceCost(rejected=2)),
                Arc(0, 6, 3, 4, EvidenceCost()),
            ),
            (
                Arc(2, 4, 2, 5, EvidenceCost()),
                Arc(2, 4, 2, 6, EvidenceCost(rejected=1)),
            ),
            (Arc(4, 5, 3, 7, EvidenceCost(rejected=2)),),
            (),
        ),
        allowed,
    )
    original = _enumerate(lattice)
    minimum = min(original.values())
    budget = budgeted_lattice(lattice, max_slack=2)
    assert budget.minimum_rejections == minimum == reachability(lattice).rejected
    for k in (0, 1, 2):
        assert _enumerate(budget.within(k)) == {
            path: cost for path, cost in original.items() if cost <= minimum + k
        }
    if allowed is not None:
        # Each rejected arc can occur under k=1, but they cannot occur together.
        assert (1, 5, 7) in _enumerate(budget.within(1))
        assert (0, 6, 7) in _enumerate(budget.within(1))
        assert (1, 6, 7) not in _enumerate(budget.within(1))
        assert (1, 6, 7) in _enumerate(budget.within(2))
