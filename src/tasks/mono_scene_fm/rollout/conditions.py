"""The generations that are compared with each other, and the steps that they share.

E038.md has what they are for. All of them are of one network, and of one clip they have the
same video and the same noise.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple, TypeAlias

from .sampler import Displacements, Read, Reads, reads_of

Drawn: TypeAlias = tuple[int, ...]  # the steps whose estimate is drawn: S of #5084

NONE: Drawn = ()
EARLIER: Drawn = (4, 8, 12)  # those of E035 and E036


def singles(steps: int) -> list[Drawn]:
    return [(t,) for t in range(1, steps)]


def every(steps: int) -> Drawn:
    return tuple(range(1, steps))


class Condition(NamedTuple):
    drawn: Drawn
    # Off: the displacements are those of the condition that draws, and nothing is drawn.
    visual: bool
    rule: Displacements
    seed: int = 0

    @property
    def name(self) -> str:
        """Also that of its directories."""
        steps = "-".join(map(str, self.drawn)) or "none"
        kind = "drawn" if self.visual or not self.drawn else "undrawn"
        return f"{self.rule}_{kind}-{steps}_seed-{self.seed}"

    def reads(self, steps: int) -> Reads:
        drawing = self.drawn if self.visual else ()
        return reads_of(steps, drawing=drawing, starts=self.drawn, rule=self.rule)


def other(rule: Displacements) -> Displacements:
    return "last-start" if rule == "step-before" else "step-before"


def candidates(steps: int) -> list[Drawn]:
    """What S is chosen from, beside none."""
    return [*singles(steps), EARLIER, every(steps)]


def to_choose(steps: int, rule: Displacements) -> list[Condition]:
    """Stage A: 18 of them, 17 without the drawings, and 2 with the other rule."""
    sets = candidates(steps)
    return [
        Condition(NONE, True, rule),
        *(Condition(s, True, rule) for s in sets),
        *(Condition(s, False, rule) for s in sets),
        *(Condition(s, True, other(rule)) for s in (NONE, EARLIER)),
    ]


def other_seeds(rule: Displacements, chosen: Drawn, second: Drawn) -> list[Condition]:
    """After the choice, which they do not change."""
    if len({NONE, chosen, second}) != 3:
        raise ValueError("Expected two different sets of drawings")
    sets = NONE, chosen, second
    return [Condition(s, True, rule, seed) for seed in (1, 2) for s in sets]


def to_report(rule: Displacements, chosen: Drawn) -> list[Condition]:
    """Stage B: the main one first."""
    if not chosen:
        raise ValueError("Expected a set of drawings")
    return [
        Condition(chosen, True, rule),
        Condition(NONE, True, rule),
        Condition(chosen, False, rule),
    ]


class Node(NamedTuple):
    """One step of all generations that have read the same until there."""

    seed: int
    number: int  # of the step
    read: Read | None
    parent: int | None  # the step before it


Paths: TypeAlias = dict[str, list[int]]  # by condition: its nodes in order


def tree(conditions: Sequence[Condition], steps: int) -> tuple[list[Node], Paths]:
    """All steps to make, each of them once.

    A node comes after its parent, and all that follow from it come before its siblings. So
    only the steps on the way to the present one have to stay in memory.
    """
    ways = {c.name: (c.seed, c.reads(steps)) for c in conditions}
    if len(ways) != len(conditions):
        raise ValueError("The same condition twice")
    # What has been read until a step sorts right before all that begins with it.
    keys = sorted({(s, reads[:n]) for s, reads in ways.values() for n in range(steps)})
    index = {key: i for i, key in enumerate(keys)}
    nodes = [
        Node(
            seed,
            len(reads) + 1,
            reads[-1] if reads else None,
            index[seed, reads[:-1]] if reads else None,
        )
        for seed, reads in keys
    ]
    return nodes, {
        name: [index[seed, reads[:n]] for n in range(steps)]
        for name, (seed, reads) in ways.items()
    }
