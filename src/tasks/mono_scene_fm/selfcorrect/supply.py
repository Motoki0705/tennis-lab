"""What every update needs, on the GPU when it begins: a grid, and at times the frames.

The grids come from RAM or the shared disk, and the frames from ``redraw.film``. Both read
ahead in the order of the updates, each on its own.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Generator, Iterable, Iterator, Sequence
from contextlib import closing
from typing import NamedTuple, Protocol

import torch
from torch import Tensor

from ..features.inputs import Row
from ..training.data import Dataset, Example
from ..training.prefetch import pinned_prefetch
from .data import is_mirrored
from .order import Step

Order = Callable[[], Iterable[Step]]  # the same steps every time


class Film(Protocol):
    """The original frames for every one of ``steps``, in this order.

    Those of ``rows[step.view]``, mirrored where the step says so: uint8 [F,448,768,3] on
    the GPU. The next ones may be written over them.
    """

    totals: dict[str, float]  # what was read and unpacked, and the seconds of it

    def __call__(self, steps: Iterator[Step], /) -> Generator[Tensor]: ...


OpenFilm = Callable[[Sequence[Row]], Film]  # of these rows


class Supplied(NamedTuple):
    step: Step
    example: Example
    frames: Tensor | None
    row: Row  # what was moved, and how long the update waited for it


def supply(
    data: Dataset, order: Order, film: Film, device: torch.device
) -> Generator[Supplied]:
    """Finish an update before asking for the next one: its grid is then written over.

    The second half of ``data.train`` is the first one mirrored.
    """
    count = len(data.train) // 2
    wanted = (step.view + count * step.mirrored for step in order())
    grids = pinned_prefetch(data.train, wanted, device, data.staging)
    films = film(step for step in order() if step.redrawn)
    with closing(grids), closing(films):
        for step in order():
            example, waited, copied, size, disk = next(grids)
            assert isinstance(example, Example)
            frames, start = None, time.monotonic()
            if step.redrawn:
                frames = next(films)
            row: Row = dict(
                prefetch_wait_seconds=waited,
                film_wait_seconds=time.monotonic() - start,
                transfer_seconds=copied,
                feature_bytes=size,
                **disk,
            )
            if (
                example.name != data.train[step.view].name
                or is_mirrored(example.row) != step.mirrored
                or (frames is not None and len(frames) != example.frames)
            ):
                raise RuntimeError(f"Update {step.done + 1}: another view arrived")
            yield Supplied(step, example, frames, row)
