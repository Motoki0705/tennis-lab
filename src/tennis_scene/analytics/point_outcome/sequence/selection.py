"""Select the connected path used by practical sequence estimates."""

from __future__ import annotations

from collections.abc import Sequence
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


def rank_transitions(
    transitions: Sequence[Row], *, frozen_policy: bool = False,
) -> tuple[list[Row], list[Row]]:
    """Return the selected edges and all edges on equally weighted best paths."""
    if not transitions:
        return [], []
    layers: list[list[Arc]] = [
        [] for _ in range(1 + max(row["stop_layer"] for row in transitions))
    ]
    rows: dict[tuple[int, Arc], Row] = {}
    ordered = sorted(transitions, key=lambda row: row["id"]) if frozen_policy else transitions
    for row in ordered:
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
    # The ledger predictions use the post-review match-sequence weights.
    path = weighted_paths(
        lattice, reachability(lattice), players=PLAYER_WEIGHT, repairs=REPAIR_WEIGHT,
        frozen_policy=frozen_policy,
    )
    return [rows[edge] for edge in path.best], [rows[edge] for edge in path.optimal]
