"""Keep complete paths within an additive evidence-rejection budget."""

from __future__ import annotations

from dataclasses import dataclass, replace

from src.tennis_scene.analytics.point_outcome.sequence.lattice import Arc, Lattice


@dataclass(frozen=True, slots=True)
class RejectionBudget:
    lattice: Lattice
    # One original score state can have several copies with different excess.
    states: tuple[tuple[int, int], ...]
    minimum_rejections: int
    max_slack: int

    def within(self, slack: int) -> Lattice:
        if not 0 <= slack <= self.max_slack:
            raise ValueError("Rejection slack exceeds the constructed budget")
        if slack == self.max_slack:
            return self.lattice
        eligible = {i for i, (_, excess) in enumerate(self.states) if excess <= slack}
        finals = self.lattice.allowed_final
        assert finals is not None
        return Lattice(
            tuple(state for state in self.lattice.initial if state in eligible),
            tuple(
                tuple(arc for arc in layer if arc.after in eligible)
                for layer in self.lattice.layers
            ),
            finals & eligible,
        )


def _remaining_rejections(lattice: Lattice) -> list[dict[int, int]]:
    """Find the cheapest suffix to an allowed terminal at each layered state."""
    remaining: list[dict[int, int]] = [{} for _ in lattice.layers]
    end = len(remaining) - 1
    allowed = lattice.allowed_final
    if end == 0:
        remaining[0].update(
            (state, 0)
            for state in lattice.initial
            if allowed is None or state in allowed
        )
    for start in range(end - 1, -1, -1):
        current = remaining[start]
        for arc in lattice.layers[start]:
            if arc.stop == end and (allowed is None or arc.after in allowed):
                remaining[end][arc.after] = 0
            tail = remaining[arc.stop].get(arc.after)
            if tail is None:
                continue
            value = arc.cost.rejected + tail
            old = current.get(arc.before)
            if old is None or value < old:
                current[arc.before] = value
    return remaining


def budgeted_lattice(lattice: Lattice, *, max_slack: int) -> RejectionBudget:
    """Expand a score state by excess rejection cost, pruning unaffordable suffixes."""
    if max_slack < 0 or not lattice.layers:
        raise ValueError(
            "Rejection budgets require nonnegative slack and a layered lattice"
        )
    remaining = _remaining_rejections(lattice)
    starts = {
        state: remaining[0][state] for state in lattice.initial if state in remaining[0]
    }
    if not starts:
        raise ValueError("No complete path has an allowed terminal state")
    minimum = min(starts.values())
    ids: dict[tuple[int, int], int] = {}
    reached: list[dict[int, set[int]]] = [{} for _ in lattice.layers]
    initial = []
    for state, suffix in starts.items():
        excess = suffix - minimum
        if excess <= max_slack:
            initial.append(ids.setdefault((state, excess), len(ids)))
            reached[0][state] = {excess}

    layers = []
    for start, layer in enumerate(lattice.layers[:-1]):
        arcs: list[Arc] = []
        for arc in layer:
            source_excess = reached[start].get(arc.before)
            if source_excess is None:
                continue
            suffix = remaining[arc.stop].get(arc.after)
            if suffix is None:
                continue
            # These increments are nonnegative. They telescope so that at a
            # terminal the excess is exactly total rejections minus minimum.
            extra = arc.cost.rejected + suffix - remaining[start][arc.before]
            for previous in source_excess:
                following = previous + extra
                if following > max_slack:
                    continue
                before_id = ids[arc.before, previous]
                after_id = ids.setdefault((arc.after, following), len(ids))
                arcs.append(replace(arc, before=before_id, after=after_id))
                reached[arc.stop].setdefault(arc.after, set()).add(following)
        reached[start].clear()
        layers.append(tuple(arcs))
    finals = frozenset(
        ids[state, excess]
        for state, variants in reached[-1].items()
        for excess in variants
    )
    return RejectionBudget(
        Lattice(tuple(initial), (*layers, ()), finals), tuple(ids), minimum, max_slack
    )
