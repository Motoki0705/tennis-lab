"""Resume safety and order-independent extraction seeds."""

from __future__ import annotations

import random

import numpy as np
import torch

from src.tasks.plcs.motion.reproducibility import (
    seed_motion,
)


def test_seed_is_stable_across_resume_and_clip_order() -> None:
    before = torch.are_deterministic_algorithms_enabled()
    try:
        seed_motion(42, "clip:a", True)
        expected = (random.random(), np.random.random(), torch.rand(1).item())
        seed_motion(42, "clip:b", True)
        seed_motion(42, "clip:a", True)
        assert (random.random(), np.random.random(), torch.rand(1).item()) == expected
        assert torch.are_deterministic_algorithms_enabled()
    finally:
        torch.use_deterministic_algorithms(before)
