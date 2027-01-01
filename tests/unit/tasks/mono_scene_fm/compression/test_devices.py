"""The comparison of two devices says how far apart they are. Here it is the CPU twice."""

import torch

from src.tasks.mono_scene_fm.compression import devices
from src.tasks.mono_scene_fm.compression.restored import restored

CPU = torch.device("cpu")


def test_the_same_and_another_result(monkeypatch) -> None:
    rng = torch.Generator().manual_seed(3)
    grid = torch.randn(2, 4, 8, 768, generator=rng).to(torch.bfloat16)
    same = devices.on_both("Q1", grid, CPU)
    assert same["same_bits"] and same["different_numbers"] == 0
    assert same["largest_relative_difference"] == 0 < same["largest_relative_loss"]
    calls = []

    def once_twice_as_large(*arguments):
        """One token of the second device."""
        found = restored(*arguments)
        calls.append(found)
        if len(calls) == 2:
            found[0, 1, 2] *= 2
        return found

    monkeypatch.setattr(devices, "restored", once_twice_as_large)
    other = devices.on_both("Q1", grid, CPU)
    assert not other["same_bits"]
    assert other["largest_relative_difference"] == 1
    assert 0.9 / 64 < other["different_numbers"] <= 1 / 64
    assert other["largest_relative_loss"] == same["largest_relative_loss"]
