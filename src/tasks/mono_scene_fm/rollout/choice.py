"""Which steps are drawn: the rule of E038.md, that was written before any of its numbers.

Only the last output of a generation counts, and only the clips of match_001. The gain of a
set S is the mean over the clips of

    100 * mean(log(error of none / error of S))    over the ball, the pelvis and the MPJPE

The limits below are not measured. They come from what the earlier C has shown.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import NamedTuple, TypeAlias

import numpy as np

from ..evaluation.compare import interval95
from ..evaluation.metrics import PRIMARY
from ..features.inputs import Row
from .conditions import EARLIER, NONE, Drawn, every, singles

ALIKE = 0.5  # of the gain: such single drawings are told apart by their worst error
CLEARLY = 2.0  # of the gain: that several drawings need beyond what is chosen so far
WORSE = 1.05  # times the error of none, at most
STEADY = ("smpl22_accel_mm", "velocity_mps/shot")  # what may not get worse than that

# The metrics of every clip, by the set that was drawn.
Ends: TypeAlias = Mapping[Drawn, Mapping[str, Mapping[str, float | None]]]


class Gain(NamedTuple):
    clips: np.ndarray  # in the order of their names
    worst: float  # the mean of the log ratio of the worst metric, in the same unit

    @property
    def mean(self) -> float:
        return float(self.clips.mean())

    def over(self, other: np.ndarray | float) -> Row:
        apart = self.clips - other
        return dict(mean=float(apart.mean()), ci95=interval95(apart))


class Choice(NamedTuple):
    drawn: Drawn | None  # None: the rule does not decide, see ``reasons``
    single: Drawn | None
    second: Drawn | None  # for the other seeds
    gains: dict[Drawn, Gain]
    dropped: dict[Drawn, dict[str, float]]  # the ratios that are too large
    reasons: list[str]


def values(ends: Ends, drawn: Drawn, metric: str) -> np.ndarray:
    clips = ends[drawn]
    found: np.ndarray = np.array([clips[c][metric] for c in sorted(clips)], np.float64)
    if not (found > 0).all():
        raise ValueError(f"{metric}: a clip without an error")
    return found


def mean_of(ends: Ends, drawn: Drawn, metric: str) -> float:
    """Over the clips that have such times at all: the same ones for all sets."""
    clips = ends[drawn].values()
    return float(np.mean([v for c in clips if (v := c[metric]) is not None]))


def gain(ends: Ends, drawn: Drawn) -> Gain:
    logs = 100 * np.stack(
        [np.log(values(ends, NONE, m) / values(ends, drawn, m)) for m in PRIMARY]
    )
    return Gain(logs.mean(0), float((-logs).mean(1).max()))


def too_bad(ends: Ends, drawn: Drawn) -> dict[str, float]:
    ratios = {m: mean_of(ends, drawn, m) / mean_of(ends, NONE, m) for m in STEADY}
    return {m: r for m, r in ratios.items() if not r <= WORSE}


def name(drawn: Drawn) -> str:
    return f"{{{','.join(map(str, drawn))}}}" if drawn else "空集合"


def choose(ends: Ends, steps: int) -> Choice:
    several = [EARLIER, every(steps)]
    sets = [*singles(steps), *several]
    if set(ends) != {NONE, *sets}:
        raise ValueError("Expected exactly the sets that were registered")
    if len({frozenset(clips) for clips in ends.values()}) != 1:
        raise ValueError("Expected the same clips for all sets")
    gains = {s: gain(ends, s) for s in sets}
    dropped = {s: bad for s in sets if (bad := too_bad(ends, s))}
    left = [s for s in sets if s not in dropped]
    reasons = [f"{name(s)} を落とした（{bad}）" for s, bad in dropped.items()]
    alone = [s for s in left if len(s) == 1]
    if not alone:
        reasons.append("1 回だけ描く条件が残らないので、自動では選ばない")
        return Choice(None, None, None, gains, dropped, reasons)
    best = max(gains[s].mean for s in alone)
    alike = [s for s in alone if gains[s].mean >= best - ALIKE]
    single: Drawn = min(alike, key=lambda s: (gains[s].worst, s))
    chosen = single
    reasons.append(
        f"1 回の中の最大は {best:.2f}。{ALIKE} 以内の {', '.join(map(name, alike))} から {name(single)}"
    )
    if gains[single].mean <= 0:
        reasons.append("1 回の最良でも改善しないので、自動では選ばない")
        return Choice(None, single, None, gains, dropped, reasons)
    for s in several:
        if s in dropped:
            continue
        more = gains[s].over(gains[chosen].clips)
        clear = more["mean"] >= CLEARLY and more["ci95"][0] > 0
        low, high = more["ci95"]
        reasons.append(
            f"{name(s)} は {name(chosen)} より {more['mean']:+.2f} [{low:+.2f}, {high:+.2f}] なので、"
            f"{'替える' if clear else '替えない'}"
        )
        chosen = s if clear else chosen
    low, _ = gains[chosen].over(0.0)["ci95"]
    if low <= 0:
        reasons.append("区間が 0 を含む。再描画の効果は 001 の検証用では示せなかった")
    others = [s for s in left if s != chosen]
    second = (
        single
        if chosen != single
        else max(others, key=lambda s: gains[s].mean, default=None)
    )
    return Choice(chosen, single, second, gains, dropped, reasons)


def listed(choice: Choice) -> Row:
    """For a file."""

    def text(drawn: Drawn | None) -> Sequence[int] | None:
        return None if drawn is None else list(drawn)

    return dict(
        drawn=text(choice.drawn),
        single=text(choice.single),
        second=text(choice.second),
        gains=[
            dict(drawn=list(s), worst=g.worst, clips=g.clips.tolist(), **g.over(0.0))
            for s, g in choice.gains.items()
        ],
        dropped=[dict(drawn=list(s), ratios=r) for s, r in choice.dropped.items()],
        reasons=choice.reasons,
        limits=dict(alike=ALIKE, clearly=CLEARLY, worse=WORSE),
    )
