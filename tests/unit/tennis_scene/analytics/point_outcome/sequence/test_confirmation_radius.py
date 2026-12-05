from __future__ import annotations

from collections.abc import Iterator

from src.tennis_scene.analytics.point_outcome.sequence.confirmation_radius import (
    rejection_distances,
)
from src.tennis_scene.analytics.point_outcome.sequence.lattice import (
    Arc,
    EvidenceCost,
    Lattice,
    reachability,
)


def test_through_arc_distances_equal_enumerated_complete_paths() -> None:
    first = Arc(0, 1, 1, 0, EvidenceCost(rejected=1, local=10))
    other = Arc(0, 2, 1, 1, EvidenceCost(rejected=2, players=40))
    jump = Arc(0, 5, 2, 2, EvidenceCost())
    join_first = Arc(1, 4, 2, 3, EvidenceCost())
    join_other = Arc(2, 4, 2, 4, EvidenceCost(rejected=2))
    unreachable = Arc(99, 4, 2, 5, EvidenceCost())
    final = Arc(4, 8, 3, 6, EvidenceCost(rejected=1))
    unfinished = Arc(5, 9, 3, 7, EvidenceCost())
    jump_final = Arc(5, 8, 3, 8, EvidenceCost(rejected=4))
    lattice = Lattice(
        (0,),
        (
            (first, other, jump),
            (join_first, join_other, unreachable),
            (final, unfinished, jump_final),
            (),
        ),
        frozenset({8}),
    )

    def paths(layer: int, state: int) -> Iterator[tuple[Arc, ...]]:
        if layer == 3 and state == 8:
            yield ()
        for arc in lattice.layers[layer]:
            if arc.before == state:
                for suffix in paths(arc.stop, arc.after):
                    yield (arc, *suffix)

    enumerated = tuple(paths(0, 0))
    assert len(enumerated) == 3
    distances = rejection_distances(lattice)
    assert distances.minimum == reachability(lattice).rejected == 2
    assert rejection_distances(Lattice(lattice.initial, lattice.layers)).minimum == 0
    for layer, arcs in enumerate(lattice.layers):
        for arc in arcs:
            expected = [
                sum(edge.cost.rejected for edge in path)
                for path in enumerated
                if arc in path
            ]
            before = distances.prefix[layer].get(arc.before)
            after = distances.suffix[arc.stop].get(arc.after)
            if expected:
                assert before is not None and after is not None
                assert before + arc.cost.rejected + after == min(expected)
                witness = distances.path_through(lattice, layer, arc)
                assert tuple(edge for _, edge in witness) in enumerated
                assert sum(edge.cost.rejected for _, edge in witness) == min(expected)
            else:
                assert before is None or after is None
