"""The contacts that a network has found, against those of the event table.

A contact is a peak of the probability of its kind. Its time comes from the parabola
through the logarithm of the peak and its two neighbours, which is exact for a Gaussian.
The weights of the loss make the learned peak broader. That moves its time by 1 ms at most.
Of two peaks closer than contacts of one kind ever were in training, the lower one goes.

A found contact and a true one of the same kind are one pair at most, and never farther
apart than the tolerance. Where the table does not know every contact of a kind, a found
one without a partner is no error. All others without a partner are.

Everything is a ratio of sums: the views of a clip are averaged first, then the clips are
added up, and the interval draws clips again. Few clips have a contact with the net, so a
mean of the ratio of each clip would leave most of them out.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import NamedTuple, TypeAlias

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment
from scipy.special import softmax

from ..evaluation.compare import BOOTSTRAP_SEED, REPLICATES
from ..features.inputs import Row
from ..selfcorrect.contacts import SAME, SHOT, Contact, Known, inside
from .sources import KINDS

Vector: TypeAlias = NDArray[np.float64]

FRAME = 1001 / 30000  # seconds
TOLERANCES = (1, 2)  # frames of 30 Hz
# Half of the first percentile of the time between contacts of one kind in training. For
# the net there was one such time, so it has that of all kinds together. Seconds.
SPACING = (0.22, 0.30, 0.23)
SURE = (0.5, 0.7, 0.9)  # probabilities of the named hitter
THRESHOLDS = tuple(round(0.05 * i, 2) for i in range(1, 20))


class Said(NamedTuple):
    """What a network said of the contacts of a view, with the slots of the teacher."""

    seconds: Vector  # F
    logits: Vector  # F,3
    hitter: Vector  # F,4: -inf for an empty slot


class Peak(NamedTuple):
    seconds: float
    probability: float
    frame: int


def read(path: Path, seconds: Vector, order: Sequence[int]) -> Said:
    """``order`` has the predicted slot of every player of the teacher."""
    with np.load(path, allow_pickle=False) as z:
        logits, hitter = (z[k].astype(np.float64) for k in ("logits", "hitter"))
    if logits.shape != (len(seconds), 3) or hitter.shape != (len(seconds), 4):
        raise ValueError(f"{path}: expected {len(seconds)} times")
    if not np.isfinite(logits).all() or np.isnan(hitter).any():
        raise ValueError(f"{path}: not finite")
    return Said(seconds, logits, hitter[:, list(order)])


def peaks(said: Said, kind: int) -> list[Peak]:
    """All that the lowest threshold lets through, the highest first."""
    logits, time = said.logits[:, kind], said.seconds
    height = -np.logaddexp(0, -logits)  # log of the probability
    around = np.pad(height, 1, constant_values=-np.inf)
    # The first frame of a level stretch.
    top = (height > around[:-2]) & (height >= around[2:])
    found = [
        Peak(summit(time, height, i), float(np.exp(height[i])), i)
        for i in map(int, np.flatnonzero(top))
        if np.exp(height[i]) >= THRESHOLDS[0]
    ]
    kept: list[Peak] = []
    for peak in sorted(found, key=lambda p: -p.probability):
        if all(abs(peak.seconds - p.seconds) >= SPACING[kind] for p in kept):
            kept.append(peak)
    return kept


def summit(time: Vector, height: Vector, i: int) -> float:
    if not 0 < i < len(time) - 1:
        return float(time[i])
    before, after = time[i] - time[i - 1], time[i + 1] - time[i]
    rise = (height[i] - height[i - 1]) / before
    fall = (height[i + 1] - height[i]) / after
    # The slope is ``rise`` half a step before the peak and ``fall`` half a step after.
    share = rise / (rise - fall)
    return float(time[i] - before / 2 + share * (before + after) / 2)


def pairs(found: Vector, true: Vector, within: float) -> list[tuple[int, int]]:
    """As many as possible, and of these the closest ones."""
    if not len(found) or not len(true):
        return []
    apart = np.abs(found[:, None] - true)
    near = apart <= within + SAME
    # One more pair is worth more than all distances together.
    cost = np.where(near, apart / within - 2.0 * (min(apart.shape) + 1), 0.0)
    rows, columns = linear_sum_assignment(cost)
    return [(int(a), int(b)) for a, b in zip(rows, columns, strict=True) if near[a, b]]


def count(said: Said, known: Known, kind: int, threshold: float) -> dict[str, float]:
    """Of one kind in one view."""
    found = [p for p in peaks(said, kind) if p.probability >= threshold]
    true = [c for c in known.contacts if c.kind == kind]
    at = np.array([p.seconds for p in found])
    times = np.array([c.seconds for c in true])
    sure = inside(at, known.known[kind]) >= 0
    row: dict[str, float] = dict(true=len(true))
    for n in TOLERANCES:
        matched = pairs(at, times, n * FRAME)
        partners = {a for a, _ in matched}
        row[f"pairs_{n}"] = len(matched)
        row[f"found_{n}"] = sum(bool(s) or i in partners for i, s in enumerate(sure))
        late = np.array([at[a] - times[b] for a, b in matched])
        row[f"late_{n}"] = float(late.sum())
        row[f"off_{n}"] = float(np.abs(late).sum())
        if kind == SHOT:
            row[f"hits_{n}"] = sum(
                right_hitter(said, found[a].frame, true[b]) for a, b in matched
            )
    return row


def right_hitter(said: Said, frame: int, contact: Contact) -> bool:
    return int(said.hitter[frame].argmax()) in contact.who


def hitters(said: Said, known: Known) -> dict[str, float]:
    """Who hit at the time of every true shot, whether it was found or not."""
    row = dict(asked=0.0, right=0.0, right_side=0.0)
    row |= {f"{name}_{p}": 0.0 for name in ("asked", "right") for p in SURE}
    for contact in known.contacts:
        if contact.kind != SHOT or len(contact.who) != 1:
            continue
        frame = int(np.abs(said.seconds - contact.seconds).argmin())
        named = int(said.hitter[frame].argmax())
        share = float(softmax(said.hitter[frame])[named])
        row["asked"] += 1
        row["right"] += named == contact.who[0]
        row["right_side"] += named // 2 == contact.who[0] // 2
        for p in SURE:
            row[f"asked_{p}"] += share >= p
            row[f"right_{p}"] += share >= p and named == contact.who[0]
    return row


Counts: TypeAlias = Mapping[str, Mapping[str, float]]  # by clip


def over_views(
    rows: Iterable[tuple[str, dict[str, float]]],
) -> dict[str, dict[str, float]]:
    """The mean of the views of every clip."""
    clips: dict[str, list[dict[str, float]]] = {}
    for clip, row in rows:
        clips.setdefault(clip, []).append(row)
    return {
        clip: {key: float(np.mean([v[key] for v in views])) for key in views[0]}
        for clip, views in sorted(clips.items())
    }


def ratio(a: Vector, b: Vector) -> Vector:
    found: Vector = np.divide(a, b, where=b > 0, out=np.full(np.shape(a), np.nan))
    return found


def f1(s: Mapping[str, Vector], n: int, right: str = "pairs") -> Vector:
    return ratio(2 * s[f"{right}_{n}"], s[f"found_{n}"] + s["true"])


def best_threshold(by_threshold: Mapping[float, Counts]) -> float:
    """The highest F1 within two frames. Of equal ones the one in the middle."""
    values = {
        t: float(np.nan_to_num(f1(summed(counts), TOLERANCES[-1])))
        for t, counts in by_threshold.items()
    }
    best = [t for t in sorted(values) if values[t] >= max(values.values()) - 1e-12]
    return best[(len(best) - 1) // 2]


def summed(counts: Counts) -> dict[str, Vector]:
    keys = next(iter(counts.values()))
    return {k: np.array(sum(row[k] for row in counts.values())) for k in keys}


def redrawn(counts: Counts) -> dict[str, Vector]:
    """The sums over clips that are drawn again, [REPLICATES]. The same clips in the same
    order get the same draws, so two runs can be compared draw by draw."""
    clips = sorted(counts)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    index = rng.integers(0, len(clips), size=(REPLICATES, len(clips)))
    return {
        k: np.array([counts[c][k] for c in clips])[index].sum(1)
        for k in counts[clips[0]]
    }


def measured(sums: Mapping[str, Mapping[str, Vector]]) -> dict[str, Vector]:
    """Every number of the tables, from the sums by kind and those of ``hitters``.
    Milliseconds are those of the pairs within two frames."""
    found: dict[str, Vector] = {}
    for n in TOLERANCES:
        for kind in KINDS:
            own = sums[kind]
            found[f"precision_{n}/{kind}"] = ratio(own[f"pairs_{n}"], own[f"found_{n}"])
            found[f"recall_{n}/{kind}"] = ratio(own[f"pairs_{n}"], own["true"])
            found[f"f1_{n}/{kind}"] = f1(own, n)
        each = [found[f"f1_{n}/{kind}"] for kind in KINDS]
        found[f"macro_f1_{n}"] = np.asarray(np.mean(each, axis=0))
        found[f"hit_f1_{n}"] = f1(sums["shot"], n, "hits")
    n = TOLERANCES[-1]
    for kind in KINDS:
        own = sums[kind]
        found[f"off_ms/{kind}"] = 1000 * ratio(own[f"off_{n}"], own[f"pairs_{n}"])
        found[f"late_ms/{kind}"] = 1000 * ratio(own[f"late_{n}"], own[f"pairs_{n}"])
    named = sums["hitter"]
    found["hitter"] = ratio(named["right"], named["asked"])
    found["hitter_side"] = ratio(named["right_side"], named["asked"])
    for p in SURE:
        found[f"hitter_sure/{p}"] = ratio(named[f"right_{p}"], named[f"asked_{p}"])
        found[f"hitter_covers/{p}"] = ratio(named[f"asked_{p}"], named["asked"])
    return found


def cell(value: Vector, draws: Vector, clips: int) -> Row:
    """A draw without any such contact has no value and is left out of the interval."""
    if not np.isfinite(value):
        return dict(rallies=clips, mean=None, ci95=None, draws=0)
    draws = draws[np.isfinite(draws)]
    bounds = np.asarray(np.quantile(draws, [0.025, 0.975]))
    return dict(
        rallies=clips,
        mean=float(value),
        ci95=[float(q) for q in bounds],
        draws=int(draws.size),
    )


def scores(run: Mapping[str, Counts], other: Mapping[str, Counts] | None = None) -> Row:
    """The numbers of ``run``, or how much larger they are than those of ``other``."""
    sides = [run] if other is None else [run, other]
    clips = {tuple(sorted(rows)) for side in sides for rows in side.values()}
    if len(clips) != 1:
        raise ValueError("Expected the same clips")
    value, draws = (
        [measured({part: sums(rows) for part, rows in side.items()}) for side in sides]
        for sums in (summed, redrawn)
    )
    return {
        name: cell(
            value[0][name] - (value[1][name] if other else 0),
            draws[0][name] - (draws[1][name] if other else 0),
            len(next(iter(clips))),
        )
        for name in value[0]
    }
