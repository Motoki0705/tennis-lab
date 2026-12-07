"""Exact sparse passes over time-ordered match hypotheses."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import accumulate
from math import exp, inf, isclose, log1p

PATH_TIE_ABS_TOLERANCE = 1e-12


@dataclass(frozen=True, slots=True)
class EvidenceCost:
    rejected: int = 0
    local: float = 0.0
    players: float = 0.0
    repairs: int = 0
    shared: tuple[tuple[float, float], ...] = ()

    def log_weight(self, players: float, repairs: float) -> float:
        shared = sum(max(local, players * vote) for local, vote in self.shared)
        return -(self.local + players * self.players + repairs * self.repairs + shared)


@dataclass(frozen=True, slots=True)
class Arc:
    before: int
    after: int
    stop: int
    choice: int
    cost: EvidenceCost


@dataclass(frozen=True, slots=True)
class Lattice:
    initial: tuple[int, ...]
    # Each layer contains outgoing arcs. The last layer has no outgoing arcs.
    layers: tuple[tuple[Arc, ...], ...]
    allowed_final: frozenset[int] | None = None


@dataclass(frozen=True, slots=True)
class Reachability:
    forward: tuple[tuple[Arc, ...], ...]
    connected: tuple[tuple[Arc, ...], ...]
    rejected: int
    prefix_endpoints: tuple[frozenset[int], ...]

    def through_windows(
        self, windows: tuple[tuple[int, int], ...]
    ) -> tuple[tuple[Arc, ...], ...]:
        """Report each window as it would be judged when that window ends."""
        rows = [tuple[Arc, ...]() for _ in self.forward]
        for first, stop in windows:
            alive = {stop: set(self.prefix_endpoints[stop])}
            for start in range(stop - 1, first - 1, -1):
                rows[start] = tuple(
                    arc for arc in self.forward[start] if arc.after in alive[arc.stop]
                )
                alive[start] = {arc.before for arc in rows[start]}
        return tuple(rows)


def reachability(lattice: Lattice, *, rules_only: bool = False) -> Reachability:
    """Keep minimum-rejection prefixes, then complete minimum-rejection paths."""
    costs: list[dict[int, int]] = [{} for _ in lattice.layers]
    costs[0].update(dict.fromkeys(lattice.initial, 0))
    for layer, best in zip(lattice.layers, costs, strict=True):
        for arc in layer:
            if arc.before not in best:
                continue
            candidate = best[arc.before] + (0 if rules_only else arc.cost.rejected)
            following = costs[arc.stop]
            if arc.after not in following or candidate < following[arc.after]:
                following[arc.after] = candidate
    if not costs[-1]:
        raise ValueError("The match lattice has no reachable final layer")
    final_costs = costs[-1]
    if lattice.allowed_final is not None:
        final_costs = {
            state: cost
            for state, cost in final_costs.items()
            if state in lattice.allowed_final
        }
        if not final_costs:
            raise ValueError("No path has the required terminal match state")
    minimum = min(final_costs.values())
    alive = [set[int]() for _ in lattice.layers]
    prefix_endpoints = (
        *(_minimum_states(row) for row in costs[:-1]),
        _minimum_states(final_costs),
    )
    alive[-1].update(prefix_endpoints[-1])
    connected = [tuple[Arc, ...]() for _ in lattice.layers]
    prefixes = connected.copy()
    for start in range(len(lattice.layers) - 2, -1, -1):
        prefixes[start] = tuple(
            arc
            for arc in lattice.layers[start]
            if arc.before in costs[start]
            and costs[arc.stop][arc.after]
            == costs[start][arc.before] + (0 if rules_only else arc.cost.rejected)
        )
        connected[start] = tuple(
            arc for arc in prefixes[start] if arc.after in alive[arc.stop]
        )
        alive[start].update(arc.before for arc in connected[start])
    return Reachability(tuple(prefixes), tuple(connected), minimum, prefix_endpoints)


def _minimum_states(costs: dict[int, int]) -> frozenset[int]:
    minimum = min(costs.values(), default=0)
    return frozenset(state for state, value in costs.items() if value == minimum)


def _log_add(left: float, right: float) -> float:
    high, low = (left, right) if left >= right else (right, left)
    return high if low == -inf else high + log1p(exp(low - high))


@dataclass(frozen=True, slots=True)
class WeightedPaths:
    # Edges present on every maximum-weight path, including after convergence.
    best: tuple[tuple[int, Arc], ...]
    # The sum of the masses for an event can be below one when it is optional.
    log_normalizer: float
    marginal: tuple[tuple[float, ...], ...]
    optimal: tuple[tuple[int, Arc], ...]


def weighted_paths(
    lattice: Lattice, support: Reachability, *, players: float, repairs: float,
    frozen_policy: bool = False,
) -> WeightedPaths:
    """Run Viterbi and sum-product on the same complete-path support."""
    alpha: list[dict[int, float]] = [{} for _ in lattice.layers]
    best: list[dict[int, float]] = [{} for _ in lattice.layers]
    back: list[dict[int, tuple[int, Arc]]] = [{} for _ in lattice.layers]
    initial = lattice.initial if len(lattice.layers) > 1 else support.prefix_endpoints[0]
    alpha[0].update(dict.fromkeys(initial, 0.0))
    best[0].update(alpha[0])
    weights = [
        tuple(arc.cost.log_weight(players, repairs) for arc in layer)
        for layer in support.connected
    ]
    for start, (layer, row_weights) in enumerate(
        zip(support.connected, weights, strict=True)
    ):
        for arc, weight in zip(layer, row_weights, strict=True):
            following = alpha[arc.stop]
            value = alpha[start][arc.before] + weight
            following[arc.after] = _log_add(following.get(arc.after, -inf), value)
            score = best[start][arc.before] + weight
            if score > best[arc.stop].get(arc.after, -inf):
                best[arc.stop][arc.after] = score
                if frozen_policy:
                    back[arc.stop][arc.after] = start, arc
    peak = max(best[-1].values())
    optimal: list[set[int]] = [set() for _ in lattice.layers]
    optimal[-1].update(
        state for state, score in best[-1].items()
        if isclose(score, peak, rel_tol=0, abs_tol=PATH_TIE_ABS_TOLERANCE)
    )
    crossings = [0] * len(lattice.layers)
    choices = []
    for start in range(len(lattice.layers) - 2, -1, -1):
        for arc, weight in zip(support.connected[start], weights[start], strict=True):
            if arc.after in optimal[arc.stop] and isclose(
                best[start][arc.before] + weight, best[arc.stop][arc.after],
                rel_tol=0, abs_tol=PATH_TIE_ABS_TOLERANCE,
            ):
                optimal[start].add(arc.before)
                crossings[start] += 1
                crossings[arc.stop] -= 1
                choices.append((start, arc))
    active = tuple(accumulate(crossings))
    agreed = tuple(edge for edge in reversed(choices) if active[edge[0]] == 1)
    if frozen_policy:
        end = len(lattice.layers) - 1
        state = max(best[end], key=best[end].__getitem__)
        ordered = []
        while end:
            start, arc = back[end][state]
            ordered.append((start, arc))
            end, state = start, arc.before
        agreed = tuple(reversed(ordered))

    normalizer = -inf
    for score in alpha[-1].values():
        normalizer = _log_add(normalizer, score)
    beta: list[dict[int, float]] = [{} for _ in lattice.layers]
    beta[-1].update(dict.fromkeys(alpha[-1], 0.0))
    marginal = [tuple[float, ...]() for _ in lattice.layers]
    for start in range(len(lattice.layers) - 2, -1, -1):
        row = []
        for arc, weight in zip(support.connected[start], weights[start], strict=True):
            suffix = beta[arc.stop][arc.after] + weight
            beta[start][arc.before] = _log_add(
                beta[start].get(arc.before, -inf), suffix
            )
            row.append(exp(alpha[start][arc.before] + suffix - normalizer))
        marginal[start] = tuple(row)
    return WeightedPaths(agreed, normalizer, tuple(marginal), tuple(reversed(choices)))
