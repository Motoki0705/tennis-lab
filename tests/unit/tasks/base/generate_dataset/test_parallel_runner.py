"""Validate worker counts before submitting work."""

from __future__ import annotations

import pytest

from src.tasks.base.generate_dataset.parallel_runner import (
    run_parallel_scene_generation,
)

pytestmark = pytest.mark.unit


def test_num_workers_below_one_raises() -> None:
    with pytest.raises(ValueError, match="num_workers >= 1"):
        list(run_parallel_scene_generation(pow, [0, 1], 2, num_workers=0))


def test_empty_indices_raises_value_error() -> None:
    # NOTE (likely bug): for an empty index list, max_workers = min(num_workers, 0)
    # == 0, and ProcessPoolExecutor rejects max_workers <= 0. So an empty workload
    # raises instead of yielding nothing. This test documents the current behavior.
    with pytest.raises(ValueError, match="max_workers must be greater than 0"):
        list(run_parallel_scene_generation(pow, [], 2, num_workers=4))
