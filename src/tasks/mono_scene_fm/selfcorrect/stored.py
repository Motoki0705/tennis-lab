"""Does the way of a drawing still make the stored features?

An update sees stored features beside those of a drawn video. So the video without any
drawing has to give the stored ones: read by ``Film``, and encoded by ``Redraw`` with the
windows, the precision and the attention of the training.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from contextlib import closing

import torch
from torch import Tensor

from ..features.inputs import Row
from ..training.disk import SharedDisk, inspect, read
from .data import FLIPPED, Grids, Views
from .order import Step
from .run import Parts

# Of the relative L2 difference of a token, the largest of a view. Set before anything
# was compared: a bit more than twice what the rounding to BF16 gives.
LIMIT = 0.01


def difference(found: Tensor, stored: Tensor) -> Row:
    """``passed`` with the same bits, or with no token further away than ``LIMIT``."""
    if found.shape != stored.shape or not found.dtype == stored.dtype == torch.bfloat16:
        raise ValueError(f"{found.shape} {found.dtype}, stored {stored.shape}")
    same = torch.equal(found.view(torch.int16), stored.view(torch.int16))
    a, b = found.float(), stored.float()
    error = (a - b).norm(dim=-1) / b.norm(dim=-1)
    largest, median = float(error.max()), float(error.median())
    return dict(
        same_bits=same,
        largest_relative_difference=largest if math.isfinite(largest) else None,
        median_relative_difference=median if math.isfinite(median) else None,
        passed=same or largest <= LIMIT,
    )


def compare(
    data: Views,
    grids: Grids,
    rows: Sequence[Row],
    parts: Parts,
    disk: SharedDisk,
    device: torch.device,
) -> Iterator[Row]:
    """Every view as it is and mirrored, each against the version of its own."""
    order = [
        Step(2 * i + mirrored, i, mirrored, [])
        for i in range(len(rows))
        for mirrored in (False, True)
    ]
    with closing(parts.film(rows)(iter(order))) as films:
        for step, frames in zip(order, films, strict=True):
            row = rows[step.view] | ({FLIPPED: True} if step.mirrored else {})
            place = grids.find(row, data.view(row).table)
            stored = read(inspect(place.file, disk)).to(device)
            yield dict(
                name=f"{row['clip']}-{row['camera']}",
                frames=row["frames"],
                flipped=step.mirrored,
                version=place.version,
                **difference(parts.encode(frames), stored),
            )
