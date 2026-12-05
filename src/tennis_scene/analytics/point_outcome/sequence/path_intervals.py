"""Exact additive and fractional extrema over complete match paths."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from itertools import pairwise

Counts = tuple[int, int]
Outcomes = frozenset[Counts]
# (numerator, denominator) for one observation.
OUTSIDE = frozenset({(0, 0)})
LOST = frozenset({(0, 1)})
WON = frozenset({(1, 1)})

# For ties pick the largest denominator, including ties against an empty sample.
Objective = tuple[int, int]
Optimize = Callable[[int, int], Objective]


@dataclass(frozen=True, slots=True)
class StatisticArc:
    before: int
    after: int
    stop: int
    fact: int


@dataclass(frozen=True, slots=True)
class StatisticPaths:
    initial: tuple[int, ...]
    layers: tuple[tuple[StatisticArc, ...], ...]
    window_starts: frozenset[int]

    def objective(
        self,
        weights: Sequence[Objective],
        *,
        independent: bool,
        window_scores: list[int] | None = None,
    ) -> Objective:
        """Maximize a linear objective on the DAG or its per-window relaxation."""
        values: list[dict[int, Objective]] = [{} for _ in self.layers]
        values[0].update(dict.fromkeys(self.initial, (0, 0)))
        for start, row in enumerate(self.layers[:-1]):
            current = values[start]
            # Every edge already belongs to a complete supported path. Within a
            # window, keep its entry-to-exit conditions even in the relaxation.
            entry = (
                max(current.values())
                if independent and start in self.window_starts
                else None
            )
            if entry is not None and window_scores is not None:
                window_scores.append(entry[0])
            for arc in row:
                previous = entry if entry is not None else current.get(arc.before)
                if previous is None:
                    continue
                score, size = weights[arc.fact]
                candidate = (previous[0] + score, previous[1] + size)
                following = values[arc.stop]
                old = following.get(arc.after)
                if old is None or candidate > old:
                    following[arc.after] = candidate
            current.clear()
        if not values[-1]:
            raise ValueError(
                "Statistic contributions require a complete supported path"
            )
        best = max(values[-1].values())
        if window_scores is not None:
            window_scores.append(best[0])
        return best


@dataclass(frozen=True, slots=True)
class Interval:
    lower: Fraction | None
    upper: Fraction | None
    zero_denominator_possible: bool | None = None


def _weight(choices: Outcomes, numerator: int, denominator: int) -> Objective:
    return max((numerator * n + denominator * d, d) for n, d in choices)


def _ratio_end(optimize: Optimize, *, upper: bool) -> Fraction | None:
    # Start outside the achievable positive-denominator ratios and use exact
    # Dinkelbach updates. Each nonzero residual moves to a different attainable
    # ratio. A zero-denominator path contributes 0 and loses ties to D > 0.
    ratio = Fraction(0 if upper else 1)
    direction = 1 if upper else -1
    while True:
        numerator = direction * ratio.denominator
        denominator = -direction * ratio.numerator
        residual, size = optimize(numerator, denominator)
        if size == 0:
            return None
        if residual == 0:
            return ratio
        ratio = Fraction((residual - denominator * size) // numerator, size)


def _interval(optimize: Optimize, *, rate: bool) -> Interval:
    if not rate:
        return Interval(Fraction(-optimize(-1, 0)[0]), Fraction(optimize(1, 0)[0]))
    lower = _ratio_end(optimize, upper=False)
    upper = _ratio_end(optimize, upper=True)
    return Interval(lower, upper, optimize(0, -1)[1] == 0)


def path_interval(
    paths: StatisticPaths,
    outcomes: Sequence[Outcomes],
    *,
    rate: bool,
    independent: bool = False,
) -> Interval:
    def optimize(numerator: int, denominator: int) -> Objective:
        weights = tuple(
            _weight(choices, numerator, denominator) for choices in outcomes
        )
        return paths.objective(weights, independent=independent)

    return _interval(optimize, rate=rate)


def uncertain_windows(paths: StatisticPaths, outcomes: Sequence[Outcomes]) -> int:
    """Count windows where the numerator or denominator contribution varies."""
    uncertain = set[int]()
    for numerator, denominator in ((1, 0), (0, 1)):
        maxima: list[int] = []
        negative_minima: list[int] = []
        for sign, scores in ((1, maxima), (-1, negative_minima)):
            weights = tuple(
                _weight(choices, sign * numerator, sign * denominator)
                for choices in outcomes
            )
            paths.objective(weights, independent=True, window_scores=scores)
        # Independent windows add their objective extrema. A change in the
        # accumulated width is exactly the width in this window's contribution.
        widths = (
            maximum + negative_minimum
            for maximum, negative_minimum in zip(maxima, negative_minima, strict=True)
        )
        uncertain.update(
            i for i, (before, after) in enumerate(pairwise(widths)) if before != after
        )
    return len(uncertain)


def independent_interval(units: Sequence[Outcomes], *, rate: bool) -> Interval:
    """Extrema for reference units with independent unresolved evidence."""

    def optimize(numerator: int, denominator: int) -> Objective:
        total = size = 0
        for choices in units:
            score, count = _weight(choices, numerator, denominator)
            total += score
            size += count
        return total, size

    return _interval(optimize, rate=rate)
