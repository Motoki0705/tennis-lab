"""The comparison of two devices says how far apart they are. Here it is the CPU twice."""

import pytest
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
    assert same["difference_over_loss"] == 0
    devices.require_near("Q1", same)
    exact = devices.on_both(devices.WITHOUT_LOSS, grid, CPU)
    assert exact["same_bits"] and exact["difference_over_loss"] is None
    devices.require_near("QL", exact)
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
    share = other["difference_over_loss"]
    assert share > 1 / 64**0.5 / same["largest_relative_loss"] / 2
    with pytest.raises(ValueError, match="do not agree"):
        devices.require_near("Q1", other)
    devices.require_near("Q1", other | dict(difference_over_loss=devices.NEAR))
    with pytest.raises(ValueError, match="do not agree"):
        devices.require_near("QL", other | dict(difference_over_loss=None))
