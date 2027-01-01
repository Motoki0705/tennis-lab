"""Bounded lookahead for immutable, mmap-backed BF16 clip features."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import replace
from itertools import chain
from typing import TypeAlias

import torch
from torch import Tensor

from ..compression.packed import Packed
from ..features.inputs import Row
from ..models.transformer import FeatureGrid
from .data import Example
from .disk import DiskGrid, Read, ReadAhead, Staging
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


def disk_grids(examples: Sequence[Sample]) -> list[DiskGrid | None]:
    return [e.disk if isinstance(e, Example) else None for e in examples]


def pinned_prefetch(
    examples: Sequence[Sample],
    indices: Iterable[int],
    device: torch.device,
    staging: Staging | None = None,
) -> Iterator[tuple[Sample, float, float, int, Row]]:
    """Queue k+1 while the caller computes k. It must finish k before advancing.

    Examples with a ``disk`` grid pass through ``staging``. If the disk is late, only the
    copy of that example starts late: nothing is taken from elsewhere or in another order.
    Those ``on_device`` are used where they are. Codes are copied as they are, and decoded
    right before their update, on its stream. Beside the update before, on the stream of
    the copies, a decoding of 14 ms made that update seconds longer. The wait for a grid
    includes its decoding, and the bytes are those copied.
    """
    order = iter(indices)
    first = next(order, None)
    if first is None:
        return
    grids = disk_grids(examples)
    if any(grids) and staging is None:
        raise ValueError("Grids on disk need the staging buffers of this process")
    stay = [isinstance(e, Example) and e.on_device for e in examples]
    sources = []
    codes = [e.codes if isinstance(e, Example) else None for e in examples]
    packed = [e.packed if isinstance(e, Example) else None for e in examples]
    for example, stays, on_disk, held, kind in zip(
        examples, stay, grids, codes, packed, strict=True
    ):
        grid = example.features
        elsewhere = on_disk is not None or held is not None
        place = device.type if stays else "meta" if elsewhere else "cpu"
        if (
            not isinstance(grid, Tensor)
            or grid.device.type != place
            or grid.dtype != torch.bfloat16
        ):
            raise ValueError(f"Expected a single shared BF16 grid per example, {place}")
        if kind is not None and (stays or not elsewhere):
            raise ValueError("Codes wait in RAM or on disk, and nowhere else")
        sources.append(grid)

    # Allocate on the compute stream. Keep both slots alive on the copy stream
    # even if the consumer unwinds with a transfer in flight.
    slots = torch.empty(
        (
            2,
            max(
                (
                    s.numel() if kind is None else kind.elements
                    for s, kind, stays in zip(sources, packed, stay, strict=True)
                    if not stays
                ),
                default=0,
            ),
        ),
        dtype=torch.bfloat16,
        device=device,
    )
    # One is enough: an update is over before the next grid is decoded.
    decoded = torch.empty(
        max(
            (s.numel() for s, kind in zip(sources, packed, strict=True) if kind),
            default=0,
        ),
        dtype=torch.bfloat16,
        device=device,
    )
    copy = torch.cuda.Stream(device=device) if device.type == "cuda" else None
    if copy is not None:
        copy.wait_stream(torch.cuda.current_stream(device))
        slots.record_stream(copy)

    def transfer(src: Tensor, dst: Tensor) -> Callable[[], float]:
        if copy is None:
            tic = time.monotonic()
            dst.copy_(src)
            elapsed = time.monotonic() - tic
            return lambda: elapsed

        begin = torch.cuda.Event(enable_timing=True)
        done = torch.cuda.Event(enable_timing=True)
        with torch.cuda.stream(copy):
            begin.record()
            dst.copy_(src, non_blocking=True)
            done.record()

        def finish() -> float:
            done.synchronize()
            return float(begin.elapsed_time(done)) / 1000

        return finish

    def decode(kind: Packed, codes: Tensor, out: Tensor) -> Row:
        start = time.monotonic()
        kind.decode(codes, out)
        if device.type == "cuda":
            torch.cuda.current_stream(device).synchronize()
        return dict(decode_seconds=time.monotonic() - start)

    def enqueue(
        step: tuple[int, Read | None], slot: int
    ) -> tuple[Sample, Callable[[], tuple[float, Row]]]:
        index, read = step
        src, held, kind = sources[index], codes[index], packed[index]
        if stay[index]:
            return examples[index], lambda: (0.0, {})
        if kind is None:
            grid = dst = slots[slot, : src.numel()].view_as(src)
        else:
            dst = slots[slot, : kind.elements]
            grid = decoded[: src.numel()].view_as(src)
        sample = replace(examples[index], features=grid)

        def there(seconds: float, info: Row) -> tuple[float, Row]:
            return seconds, info if kind is None else info | decode(kind, dst, grid)

        if read is None:
            finish = transfer(src if held is None else held, dst)
            return sample, lambda: there(finish(), {})
        assert ahead is not None
        reader = ahead
        early = reader.receive(read) if read.check.done() else None
        started = None if early is None else transfer(early[0], dst)

        def arrive() -> tuple[float, Row]:
            if early is not None and started is not None:
                seconds, info = started(), early[1]
            else:
                staged, info = reader.receive(read)
                seconds = transfer(staged, dst)()
            reader.release(read)
            return there(seconds, info)

        return sample, arrive

    with ExitStack() as stack:
        ahead: ReadAhead | None = None
        steps: Iterator[tuple[int, Read | None]]
        steps = ((index, None) for index in chain([first], order))
        if staging is not None and any(grids):
            ahead = stack.enter_context(
                ReadAhead(staging, grids, chain([first], order))
            )
            steps = iter(ahead.take, None)
        pending = enqueue(next(steps), 0)
        for turn, later in enumerate(chain(steps, [None])):
            sample, finish = pending
            start = time.monotonic()
            seconds, info = finish()
            waited = time.monotonic() - start
            if later is not None:
                pending = enqueue(later, (turn + 1) % 2)
            assert isinstance(sample.features, Tensor)
            size = sample.features.nbytes
            if isinstance(sample, Example):
                if sample.on_device:
                    size = 0
                elif sample.packed is not None:
                    size = sample.packed.elements * sample.features.itemsize
            yield sample, waited, seconds, size, info
