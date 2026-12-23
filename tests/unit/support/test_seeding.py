"""Every test starts from the same Python, NumPy and Torch random state."""

from __future__ import annotations

import random

import numpy as np
import pytest
import torch


def _draws() -> tuple[float, float, list[float], list[int]]:
    return (
        random.random(),
        float(np.random.rand()),
        torch.rand(3).tolist(),
        torch.randperm(8).tolist(),
    )


@pytest.mark.parametrize("repeat", range(2))
def test_random_state_equals_a_full_reseed(repeat: int) -> None:
    """The second case starts after the first one has consumed random numbers."""
    initial = _draws()

    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)

    assert _draws() == initial
