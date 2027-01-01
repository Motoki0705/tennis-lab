"""Updates and reads side by side, as ``selfcorrect.supply`` runs them.

- The features of the next ``ahead`` updates that need the shared disk are read in their
  order, one after the other at the full rate. A buffer is free again when its update
  begins.
- The frames of the next two updates that draw go before them: a read of features waits
  while frames are read. One thread reads and unpacks the frames.
- While an update computes, the features of the next one go to the GPU, if they are there.
  If not, they go when they have come, and the update waits for both.

Nothing else is modelled: the rate does not change with time, and nothing fails.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Sequence
from heapq import heapify, heappop, heappush
from typing import NamedTuple

FILMS = 2  # that ``redraw.film`` holds


class Need(NamedTuple):
    """Seconds that one update takes of everything, each of them alone."""

    compute: float
    read: float = 0.0  # its features from the shared disk
    beside: float = 0.0  # from RAM to the GPU, while the update before it computes
    film: float = 0.0  # its frames from the shared disk
    unpack: float = 0.0  # its frames, before they can be used
    restore: float = 0.0  # its frames on the GPU, while nothing else runs there


class Wait(NamedTuple):
    features: float
    film: float


def _between(begin: float, work: float, taken: Iterable[tuple[float, float]]) -> float:
    """The end of ``work`` that rests while the disk is ``taken``."""
    for start, end in taken:
        if end <= begin:
            continue
        if start > begin:
            if begin + work <= start:
                break
            work -= start - begin
        begin = end
    return begin + work


def simulate(needs: Sequence[Need], ahead: int = 8, latency: float = 0.0) -> list[Wait]:
    """How long every update waits. ``latency`` is from the end of a read until its bytes
    can be used, and does not keep the disk busy."""
    reads = iter([need.read for need in needs if need.read])
    films = iter([(need.film, need.unpack) for need in needs if need.film])
    coming: deque[float] = deque()  # the ends of the reads of features
    shown: deque[float] = deque()  # when the frames can be used
    taken: deque[tuple[float, float]] = deque(maxlen=FILMS + 1)  # by frames
    last = unpacker = 0.0

    def read_features(now: float) -> None:
        nonlocal last
        while len(coming) < ahead and (work := next(reads, None)) is not None:
            last = _between(max(now, last), work, taken)
            coming.append(last)

    def read_films(now: float) -> None:
        nonlocal last, unpacker
        while len(shown) < FILMS and (film := next(films, None)) is not None:
            begin = max(now, unpacker)
            taken.append((begin, begin + film[0]))
            for i, end in enumerate(coming):
                if end > begin:
                    coming[i] = end + film[0]
            if last > begin:
                last += film[0]
            unpacker = begin + film[0] + latency + film[1]
            shown.append(unpacker)

    read_films(0.0)
    read_features(0.0)
    waits, now, before = [], 0.0, 0.0
    for need in needs:
        # ``before`` is when the update before this one had its features.
        ready = before
        if need.read and (end := coming.popleft() + latency) > before:
            ready = max(now, end)
        begin = max(now, ready + need.beside)
        read_features(begin)
        start = begin
        if need.film:
            start = max(begin, shown.popleft()) + need.restore
            read_films(start)
        waits.append(Wait(begin - now, start - begin))
        before, now = begin, start + need.compute
    return waits


def fixed(sizes: Sequence[float], room: float) -> set[int]:
    """Those that stay in RAM from the start to the end: the largest ones until one does
    not fit, as ``allmatch.placement.split`` takes them."""
    kept: set[int] = set()
    for at in sorted(range(len(sizes)), key=lambda i: (-sizes[i], i)):
        room -= sizes[at]
        if room < 0:
            break
        kept.add(at)
    return kept


def farthest(
    order: Sequence[int], sizes: Sequence[float], room: float
) -> tuple[set[int], list[bool]]:
    """What is in RAM at the start, and which updates find their features there, if what
    is needed last of all leaves first.

    The rule looks at the whole order, as Belady's does, but the sizes differ here. So
    another choice can read fewer bytes: this is no lower bound.
    """
    never = len(order)
    following, seen = [never] * never, dict[int, int]()
    for i in range(never - 1, -1, -1):
        following[i] = seen.get(order[i], never)
        seen[order[i]] = i
    begin: set[int] = set()
    used = 0.0
    for at in sorted(seen, key=lambda key: seen[key]):
        if used + sizes[at] > room:
            break
        begin.add(at)
        used += sizes[at]
    until = {at: seen[at] for at in begin}  # the next update that needs it
    queue = [(-i, at) for at, i in until.items()]
    heapify(queue)
    hits = []
    for i, at in enumerate(order):
        hits.append(at in until)
        if at not in until:
            used += sizes[at]
        until[at] = following[i]
        heappush(queue, (-following[i], at))
        while used > room:
            due, oldest = heappop(queue)
            if until.get(oldest) == -due:  # else it has been used since
                del until[oldest]
                used -= sizes[oldest]
    return begin, hits
