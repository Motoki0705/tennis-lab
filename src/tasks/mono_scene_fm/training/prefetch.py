"""Bounded lookahead for immutable, mmap-backed BF16 clip features."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from itertools import chain
from typing import TypeAlias

import torch
from torch import Tensor

from ..models.transformer import FeatureGrid
from .data import Example
from .web_2d import WebExample

Sample: TypeAlias = Example | WebExample


def streams(features: FeatureGrid) -> tuple[Tensor, ...]:
    return features if isinstance(features, tuple) else (features,)


def prefetch(
    examples: Sequence[Sample], indices: Iterable[int], *, pin: bool
) -> Iterator[tuple[Sample, float, int]]:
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

    def stage(slot: int, index: int) -> Sample:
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


def pinned_prefetch(
    examples: Sequence[Sample], indices: Iterable[int], device: torch.device
) -> Iterator[tuple[Sample, float, float, int]]:
    """Queue k+1 while the caller computes k. It must finish k before advancing."""
    order = iter(indices)
    first = next(order, None)
    if first is None:
        return
    sources = []
    for example in examples:
        grid = example.features
        if (
            not isinstance(grid, Tensor)
            or grid.device.type != "cpu"
            or grid.dtype != torch.bfloat16
        ):
            raise ValueError("Expected a single shared CPU BF16 grid per example")
        sources.append(grid)

    # Allocate on the compute stream. Keep both slots alive on the copy stream
    # even if the consumer unwinds with a transfer in flight.
    slots = torch.empty(
        (2, max(s.numel() for s in sources)), dtype=torch.bfloat16, device=device
    )
    copy = torch.cuda.Stream(device=device) if device.type == "cuda" else None
    if copy is not None:
        copy.wait_stream(torch.cuda.current_stream(device))
        slots.record_stream(copy)

    def enqueue(index: int, slot: int) -> tuple[Sample, Callable[[], float]]:
        src = sources[index]
        dst = slots[slot, : src.numel()].view_as(src)
        sample = replace(examples[index], features=dst)
        if copy is None:
            tic = time.monotonic()
            dst.copy_(src)
            elapsed = time.monotonic() - tic
            return sample, lambda: elapsed

        begin = torch.cuda.Event(enable_timing=True)
        done = torch.cuda.Event(enable_timing=True)
        with torch.cuda.stream(copy):
            begin.record()
            dst.copy_(src, non_blocking=True)
            done.record()

        def finish() -> float:
            done.synchronize()
            return float(begin.elapsed_time(done)) / 1000

        return sample, finish

    pending = enqueue(first, 0)
    for turn, later in enumerate(chain(order, [None])):
        sample, finish = pending
        start = time.monotonic()
        seconds = finish()
        waited = time.monotonic() - start
        if later is not None:
            pending = enqueue(later, (turn + 1) % 2)
        assert isinstance(sample.features, Tensor)
        yield sample, waited, seconds, sample.features.nbytes
