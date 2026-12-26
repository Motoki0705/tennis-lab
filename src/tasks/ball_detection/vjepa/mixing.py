"""Mix training pairs in memory, because the feature disk is slow at random reads.

Each update reads one second of one view (16 consecutive time steps), replaces
the oldest pairs of the buffer with those that have a teacher, and draws its
batch from the whole buffer. The order of the reads and the draws come from the
seed and a counter; a slow disk delays an update and never changes its content.
"""

from __future__ import annotations

import itertools
from collections import deque
from collections.abc import Callable, Generator, Iterable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import TypeVar

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

from src.tasks.ball_detection.vjepa.features import FeatureFile
from src.tasks.ball_detection.vjepa.targets import PairTargets
from src.utils.resource_guard import available_ram_bytes

Item = TypeVar("Item")
Result = TypeVar("Result")
_ORDER, _DRAW = 0, 1  # independent random streams of one seed


@dataclass(frozen=True)
class Chunk:
    view: int
    pairs: NDArray[np.int64]  # the time steps with a teacher


@dataclass(frozen=True)
class Pairs:
    features: Tensor  # BF16 [K, H, W, D]
    uv: Tensor  # [K, 2, 2]
    valid: Tensor  # bool [K, 2]


def plan_chunks(targets: Sequence[PairTargets], length: int) -> tuple[Chunk, ...]:
    """Cut every view into ``length`` consecutive time steps; skip those without a teacher."""
    chunks = []
    for view, target in enumerate(targets):
        usable = target.usable
        for part in np.split(usable, np.flatnonzero(np.diff(usable // length)) + 1):
            if len(part):
                chunks.append(Chunk(view, part))
    return tuple(chunks)


def chunk_order(chunks: Sequence[Chunk], seed: int) -> Iterator[Chunk]:
    """Endless passes over all chunks, each pass in its own order."""
    for epoch in itertools.count():
        for index in np.random.default_rng([seed, _ORDER, epoch]).permutation(len(chunks)):
            yield chunks[index]


def draw(seed: int, update: int, *, buffer: int, batch: int) -> Tensor:
    """Buffer slots of one update, without repetition."""
    slots = np.random.default_rng([seed, _DRAW, update]).choice(buffer, batch, replace=False)
    return torch.from_numpy(slots)


def load_chunk(
    chunk: Chunk, files: Sequence[FeatureFile], targets: Sequence[PairTargets]
) -> Pairs:
    target, steps = targets[chunk.view], torch.from_numpy(chunk.pairs)
    return Pairs(files[chunk.view].read_pairs(chunk.pairs), target.uv[steps], target.valid[steps])


def read_ahead(
    load: Callable[[Item], Result], items: Iterable[Item], depth: int
) -> Generator[Result]:
    """Load in order on one thread, at most ``depth`` items ahead of the consumer."""
    remaining = iter(items)
    with ThreadPoolExecutor(1, thread_name_prefix="vjepa-features") as pool:
        pending = deque(pool.submit(load, item) for item in itertools.islice(remaining, depth))
        while pending:
            result = pending.popleft().result()
            pending.extend(pool.submit(load, item) for item in itertools.islice(remaining, 1))
            yield result


class MixingBuffer:
    """A ring of feature pairs in host memory; new pairs overwrite the oldest."""

    def __init__(self, capacity: int, shape: tuple[int, int, int]) -> None:
        self.features = torch.empty((capacity, *shape), dtype=torch.bfloat16)
        self.uv = torch.empty((capacity, 2, 2))
        self.valid = torch.zeros((capacity, 2), dtype=torch.bool)
        self.capacity = capacity
        self.inserted = 0

    @property
    def full(self) -> bool:
        return self.inserted >= self.capacity

    def insert(self, pairs: Pairs) -> Tensor:
        """Return the slots that now hold the pairs, in their order."""
        count = len(pairs.valid)
        if count > self.capacity:
            raise ValueError("A chunk must fit into the mixing buffer")
        slots = torch.arange(self.inserted, self.inserted + count) % self.capacity
        self.features.index_copy_(0, slots, pairs.features)
        self.uv[slots] = pairs.uv
        self.valid[slots] = pairs.valid
        self.inserted += count
        return slots

    def take(self, slots: Tensor, *, features: Tensor) -> Pairs:
        """Copy the drawn pairs; ``features`` is the reusable destination."""
        if not self.full:
            raise ValueError("Fill the mixing buffer before drawing from it")
        torch.index_select(self.features, 0, slots, out=features)
        return Pairs(features, self.uv[slots], self.valid[slots])


def require_host_memory(
    *, pairs: int, pair_bytes: int, reserve_bytes: int, available: int | None = None
) -> dict[str, int]:
    """Stop before allocating features that do not fit. The buffer never shrinks by itself."""
    available = available_ram_bytes() if available is None else available
    required = pairs * pair_bytes + reserve_bytes
    if required > available:
        raise MemoryError(
            f"{pairs} feature pairs need {pairs * pair_bytes / 1e9:.1f} GB and {reserve_bytes / 1e9:.1f} GB "
            f"stay reserved, but only {available / 1e9:.1f} GB of host memory are available. "
            "Free memory or choose a smaller --buffer-pairs explicitly."
        )
    return dict(required_bytes=required, available_bytes=available)
