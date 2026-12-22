"""Bounded lookahead for immutable, mmap-backed BF16 clip features."""

from __future__ import annotations

import time
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from itertools import chain

import torch
from torch import Tensor

from ..models.transformer import FeatureGrid
from .data import Example


def streams(features: FeatureGrid) -> tuple[Tensor, ...]:
    return features if isinstance(features, tuple) else (features,)


def prefetch(
    examples: list[Example], indices: Iterable[int], *, pin: bool
) -> Iterator[tuple[Example, float, int]]:
    """Two reusable CPU slots. Consumers must finish an update before advancing."""
    order = iter(indices)
    first = next(order, None)
    if first is None:
        return
    grids = [streams(e.features) for e in examples]

    def buffers() -> tuple[Tensor, ...]:
        return tuple(
            torch.empty(
                max(t.numel() for t in source), dtype=source[0].dtype, pin_memory=pin
            )
            for source in zip(*grids, strict=True)
        )

    slots = buffers(), buffers()

    def stage(slot: int, index: int) -> Example:
        parts = tuple(
            dst[: src.numel()].view_as(src).copy_(src)
            for dst, src in zip(slots[slot], grids[index], strict=True)
        )
        return replace(examples[index], features=parts if len(parts) > 1 else parts[0])

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="fm-read") as pool:
        job = pool.submit(stage, 0, first)
        for turn, later in enumerate(chain(order, [None])):
            start = time.monotonic()
            sample = job.result()
            waited = time.monotonic() - start
            if later is not None:
                job = pool.submit(stage, (turn + 1) % 2, later)
            yield sample, waited, sum(t.nbytes for t in streams(sample.features))
