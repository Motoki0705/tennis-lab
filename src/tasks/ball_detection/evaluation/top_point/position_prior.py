"""Position-only reference: always answer each camera's most frequent grid cell.

Same definition as the ``prior`` of the #4891 probe: a 28x48 grid, one count
per training point, the first cell on ties, and the centre of that cell.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.tasks.ball_detection.evaluation.top_point.cases import SOURCE_SIZE, Case
from src.tasks.ball_detection.evaluation.top_point.predictions import TopPoints

GRID = (28, 48)  # rows, columns: the V-JEPA token grid at 768x448


def _cells(case: Case) -> NDArray[np.int64]:
    """Grid cells of the points inside the image; the probe drops the others too."""
    height, width = GRID
    column, row = np.floor(
        (case.xy[case.observed] + 0.5) / np.divide(SOURCE_SIZE, (width, height))
    ).astype(np.int64).T
    inside = (column >= 0) & (column < width) & (row >= 0) & (row < height)
    cells: NDArray[np.int64] = (row * width + column)[inside]
    return cells


def most_frequent_cell(cases: Iterable[Case]) -> tuple[NDArray[np.float64], float]:
    """Centre of the cell in source pixels, and its share of the points."""
    height, width = GRID
    counts = np.bincount(np.concatenate([_cells(case) for case in cases]), minlength=height * width)
    if not counts.any():
        raise ValueError("No observed training point for this camera")
    best = int(counts.argmax())
    cell = np.divide(SOURCE_SIZE, (width, height))
    centre: NDArray[np.float64] = (np.array([best % width, best // width]) + 0.5) * cell - 0.5
    return centre, float(counts[best] / counts.sum())


def describe(train: tuple[Case, ...]) -> dict[str, Any]:
    observed = sum(int(case.observed.sum()) for case in train)
    used = sum(len(_cells(case)) for case in train)
    return dict(source="position_prior", grid=list(GRID), train_views=len(train),
                train_points=used, train_points_outside_image=observed - used)


def predict(train: tuple[Case, ...], cases: tuple[Case, ...]) -> Iterator[tuple[Case, TopPoints]]:
    answers = {
        camera: most_frequent_cell(case for case in train if case.camera == camera)
        for camera in sorted({case.camera for case in cases})
    }
    for case in cases:
        centre, share = answers[case.camera]
        n = len(case.frame)
        yield case, TopPoints(
            case.frame, np.tile(centre.astype(np.float32), (n, 1)),
            np.full(n, share, np.float32), np.ones(n, bool),
        )
