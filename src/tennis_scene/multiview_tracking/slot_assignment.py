"""Globally allocate exclusive, time-ordered paths through fixed player cores."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from time import perf_counter
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix

from src.tennis_scene.multiview_tracking.schema import DEFAULT_SLOT_TIME_LIMIT_SECONDS

_START, _END = -1, -2
_INTEGER_TOLERANCE = 1e-6

SolveStatus = Literal[
    "optimal",
    "time_limit_feasible",
    "time_limit_no_solution",
    "infeasible",
    "solver_error",
    "anchor_conflict",
]


@dataclass(frozen=True)
class FragmentLink:
    before: int
    after: int
    cost: float
    position_residual_m: float
    velocity_difference_mps: float | None
    log_bone_difference: float
    shared_bones: int
    appearance_cost: float = 0.0
    split_continuation: bool = False


@dataclass(frozen=True)
class SlotAssignment:
    core: int
    fragments: tuple[int, ...]
    links: tuple[tuple[FragmentLink, float | None], ...]


@dataclass(frozen=True)
class SolverDiagnostics:
    status: SolveStatus
    variables: int
    constraints: int
    calls: int
    margin_calls: int
    unresolved_margins: int
    objective: float | None
    mip_gap: float | None
    anchor_conflicts: tuple[tuple[int, ...], ...] = ()


@dataclass(frozen=True)
class SolverTiming:
    total_seconds: float
    margin_seconds: float


@dataclass(frozen=True)
class SlotSolution:
    assignments: tuple[SlotAssignment, ...]
    diagnostics: SolverDiagnostics
    timing: SolverTiming


@dataclass(frozen=True)
class _Fit:
    status: SolveStatus
    chosen: NDArray[np.int64] | None = None
    gap: float | None = None


def reachable_fragments(core: int, links: list[FragmentLink]) -> set[int]:
    """Find fragments on a path through the core, with links sorted by source time."""
    earlier = {core}
    later = {core}
    for link in reversed(links):
        if link.after in earlier:
            earlier.add(link.before)
    for link in links:
        if link.before in later:
            later.add(link.after)
    return earlier | later


def assign_slots(
    cores: tuple[int, ...],
    rewards: dict[int, float],
    links: list[FragmentLink],
    *,
    exclusive_groups: tuple[tuple[int, ...], ...] = (),
    time_limit_seconds: float = DEFAULT_SLOT_TIME_LIMIT_SECONDS,
) -> SlotSolution:
    """Choose one path through each core under a shared solve and margin deadline."""
    if not isfinite(time_limit_seconds) or time_limit_seconds <= 0:
        raise ValueError("The slot solver requires a finite positive time limit")
    start_time = perf_counter()
    deadline = start_time + time_limit_seconds
    core_set = set(cores)
    if len(core_set) != len(cores) or not core_set <= rewards.keys():
        raise ValueError("Slot cores must be distinct known fragments")
    if any(
        not set(group) <= rewards.keys() or len(set(group)) != len(group)
        for group in exclusive_groups
    ):
        raise ValueError("Slot exclusion groups must contain distinct known fragments")
    conflicts = tuple(
        group for group in exclusive_groups if len(core_set.intersection(group)) > 1
    )
    if conflicts:
        return SlotSolution(
            (),
            SolverDiagnostics(
                "anchor_conflict",
                0,
                len(exclusive_groups),
                0,
                0,
                0,
                None,
                None,
                conflicts,
            ),
            SolverTiming(perf_counter() - start_time, 0.0),
        )
    # Constraints on flow balance, mandatory cores and exclusive fragment use
    # make every integral solution a set of paths in the time-ordered graph.
    variables: list[tuple[int, int, int, FragmentLink | None]] = []
    objectives = []
    exclusivity = {fragment: [i] for i, fragment in enumerate(rewards)}
    lower: list[float] = [0.0] * len(rewards)
    upper: list[float] = [1.0] * len(rewards)
    rows: list[int] = []
    cols: list[int] = []
    values: list[float] = []

    def add_row(lo: float, hi: float) -> int:
        index = len(lower)
        lower.append(lo)
        upper.append(hi)
        return index

    for group in exclusive_groups:
        row = add_row(0.0, 1.0)
        for fragment in group:
            exclusivity[fragment].append(row)

    for slot, core in enumerate(cores):
        other_cores = core_set - {core}
        options = [
            link
            for link in links
            if link.before not in other_cores and link.after not in other_cores
        ]
        usable = reachable_fragments(core, options)
        balance = {fragment: add_row(0.0, 0.0) for fragment in sorted(usable)}
        start = add_row(1.0, 1.0)
        visit_core = add_row(1.0, 1.0)
        edges: list[tuple[int, int, FragmentLink | None]] = [
            (_START, fragment, None) for fragment in balance
        ]
        edges.extend(
            (link.before, link.after, link)
            for link in options
            if link.before in usable and link.after in usable
        )
        edges.extend((fragment, _END, None) for fragment in balance)
        for before, after, link in edges:
            column = len(variables)
            variables.append((slot, before, after, link))
            # The core contributes a constant. Omit it from the objective so
            # differences in margin reflect the optional fragment evidence.
            reward = rewards[after] if after >= 0 and after != core else 0.0
            objectives.append(
                (link.cost + link.appearance_cost if link is not None else 0.0) - reward
            )
            constraints = (
                [(start, 1.0)] if before == _START else [(balance[before], -1.0)]
            )
            if after >= 0:
                constraints.append((balance[after], 1.0))
                constraints.extend((row, 1.0) for row in exclusivity[after])
            if after == core:
                constraints.append((visit_core, 1.0))
            for row, value in constraints:
                rows.append(row)
                cols.append(column)
                values.append(value)

    if not any(link is not None for _, _, _, link in variables):
        return SlotSolution(
            tuple(SlotAssignment(core, (core,), ()) for core in cores),
            SolverDiagnostics("optimal", len(variables), len(lower), 0, 0, 0, 0.0, 0.0),
            SolverTiming(perf_counter() - start_time, 0.0),
        )

    matrix = csc_matrix((values, (rows, cols)), shape=(len(lower), len(variables)))
    constraints = LinearConstraint(matrix, lower, upper)
    objective = np.asarray(objectives, dtype=np.float64)

    calls = 0

    def solve(exclude: int | None = None) -> _Fit:
        nonlocal calls
        remaining = deadline - perf_counter()
        if remaining <= 0:
            return _Fit("time_limit_no_solution")
        bound: NDArray[np.float64] = np.ones(len(variables), np.float64)
        if exclude is not None:
            bound[exclude] = 0.0
        calls += 1
        fit = milp(
            objective,
            integrality=np.ones(len(variables), np.uint8),
            bounds=Bounds(0.0, bound),
            constraints=constraints,
            options={"mip_rel_gap": 0.0, "time_limit": remaining},
        )
        if fit.status == 2:
            return _Fit("infeasible")
        if fit.status not in (0, 1):
            return _Fit("solver_error")
        if fit.x is None:
            return _Fit("time_limit_no_solution" if fit.status == 1 else "solver_error")
        integer = (fit.x > 0.5).astype(np.float64)
        activity = matrix @ integer
        if (
            not np.allclose(fit.x, integer, atol=_INTEGER_TOLERANCE, rtol=0)
            or (integer > bound).any()
            or (activity < constraints.lb - _INTEGER_TOLERANCE).any()
            or (activity > constraints.ub + _INTEGER_TOLERANCE).any()
        ):
            return _Fit("time_limit_no_solution" if fit.status == 1 else "solver_error")
        gap = getattr(fit, "mip_gap", None)
        return _Fit(
            "optimal" if fit.status == 0 else "time_limit_feasible",
            np.flatnonzero(integer),
            float(gap) if gap is not None and isfinite(gap) else None,
        )

    primary = solve()
    if primary.chosen is None:
        return SlotSolution(
            (),
            SolverDiagnostics(
                primary.status,
                len(variables),
                len(lower),
                calls,
                0,
                0,
                None,
                primary.gap,
            ),
            SolverTiming(perf_counter() - start_time, 0.0),
        )
    optimum_cost = float(objective[primary.chosen].sum())
    chosen: tuple[dict[int, tuple[int, FragmentLink | None, float | None]], ...] = (
        tuple({} for _ in cores)
    )
    unresolved = 0
    primary_calls = calls
    margin_start = perf_counter()
    for index in primary.chosen:
        slot, before, after, link = variables[index]
        # Both optima are needed for a numerical margin. The caller propagates
        # the unresolved state to the observations that depend on the join.
        margin = None
        if link is not None:
            if primary.status == "optimal":
                alternative = solve(int(index))
                if alternative.chosen is not None and alternative.status == "optimal":
                    difference = (
                        float(objective[alternative.chosen].sum()) - optimum_cost
                    )
                    if difference < -1e-7:
                        raise RuntimeError(
                            "Removing an integration link improved the slot optimum"
                        )
                    margin = max(0.0, difference)
            unresolved += margin is None
        chosen[slot][before] = (after, link, margin)
    margin_seconds = perf_counter() - margin_start
    result = []
    for core, successors in zip(cores, chosen, strict=True):
        fragment, _, _ = successors[_START]
        path = [fragment]
        used = []
        while True:
            following, link, margin = successors[fragment]
            if link is None:
                break
            used.append((link, margin))
            path.append(following)
            fragment = following
        result.append(SlotAssignment(core, tuple(path), tuple(used)))
    return SlotSolution(
        tuple(result),
        SolverDiagnostics(
            primary.status,
            len(variables),
            len(lower),
            calls,
            calls - primary_calls,
            unresolved,
            optimum_cost,
            primary.gap,
        ),
        SolverTiming(perf_counter() - start_time, margin_seconds),
    )
