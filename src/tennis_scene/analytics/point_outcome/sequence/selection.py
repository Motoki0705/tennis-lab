"""Select the connected path used by practical sequence estimates."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from src.tennis_scene.analytics.point_outcome.sequence.lattice import (
    Arc,
    EvidenceCost,
    Lattice,
    reachability,
    weighted_paths,
)

Row = dict[str, Any]
PLAYER_WEIGHT = 0.5
REPAIR_WEIGHT = 2.0


def most_likely_transitions(
    transitions: Sequence[Row], *, frozen_policy: bool = False,
) -> list[Row]:
    """Report stored edges shared by the maximum-weight feasible paths."""
    selected, _ = rank_transitions(transitions, frozen_policy=frozen_policy)
    return selected


def _transition_lattice(transitions: Sequence[Row]) -> tuple[Lattice, dict[tuple[int, Arc], Row]]:
    layers: list[list[Arc]] = [
        [] for _ in range(1 + max(row["stop_layer"] for row in transitions))
    ]
    rows: dict[tuple[int, Arc], Row] = {}
    for row in transitions:
        cost = row["evidence"]["cost"]
        arc = Arc(
            row["before_state"],
            row["after_state"],
            row["stop_layer"],
            row["option_id"],
            EvidenceCost(
                **{**cost, "shared": tuple(tuple(pair) for pair in cost["shared"])}
            ),
        )
        start = row["start_layer"]
        layers[start].append(arc)
        rows[start, arc] = row
    lattice = Lattice(
        tuple(sorted({arc.before for arc in layers[0]})),
        tuple(tuple(layer) for layer in layers),
    )
    return lattice, rows


def first_minimum_path(
    transitions: Sequence[Row], option_indices: Mapping[int, int],
) -> tuple[Row, ...]:
    """Choose a complete minimum-rejection path in stable projection order."""
    if not transitions:
        return ()
    lattice, rows = _transition_lattice(transitions)
    connected = reachability(lattice).connected
    path = []
    start = 0
    state = None
    while start < len(connected) - 1:
        # All connected continuations attain the same global minimum. Projection
        # indices and lattice states survive a re-ingest with new database IDs.
        pick = min(
            (arc for arc in connected[start] if state is None or arc.before == state),
            key=lambda arc: (option_indices[arc.choice], arc.before, arc.after, arc.stop),
        )
        path.append(rows[start, pick])
        start, state = pick.stop, pick.after
    return tuple(path)


def rank_transitions(
    transitions: Sequence[Row], *, frozen_policy: bool = False,
) -> tuple[list[Row], list[Row]]:
    """Return the selected edges and all edges on equally weighted best paths."""
    if not transitions:
        return [], []
    ordered = sorted(transitions, key=lambda row: row["id"]) if frozen_policy else transitions
    lattice, rows = _transition_lattice(ordered)
    # The ledger predictions use the post-review match-sequence weights.
    path = weighted_paths(
        lattice, reachability(lattice), players=PLAYER_WEIGHT, repairs=REPAIR_WEIGHT,
        frozen_policy=frozen_policy,
    )
    return [rows[edge] for edge in path.best], [rows[edge] for edge in path.optimal]
