"""One name and one grid give what the file of that scheme would give back."""

from __future__ import annotations

import pytest
import torch

from src.tasks.mono_scene_fm.compression.restored import restored
from src.tasks.mono_scene_fm.compression.schemes import schemes


def grid_of(frames: int = 17) -> torch.Tensor:
    rng = torch.Generator().manual_seed(3)
    return torch.randn(frames, 4, 8, 768, generator=rng).to(torch.bfloat16)


@pytest.mark.parametrize("name", ["Q0", "QL-zstd1-bytes-channel", "QL-lz4-bytes-token"])
def test_without_a_loss(name: str) -> None:
    grid = grid_of(2)
    found = restored(name, grid)
    assert torch.equal(found.view(torch.int16), grid.view(torch.int16))


@pytest.mark.parametrize("name", ["Q1", "Q2", "Q1-P", "Qf"])
def test_even_steps_are_near(name: str) -> None:
    """At most half a step, of the largest number of all, and what BF16 rounds away."""
    grid = grid_of()
    before = grid.clone()
    found = restored(name, grid)
    assert found.dtype == torch.bfloat16 and found.shape == grid.shape
    error = (found.float() - grid.float()).norm(dim=-1) / grid.float().norm(dim=-1)
    step = float(grid.abs().max()) / 127
    assert 0 < error.max() < step / 2 + 2**-8
    assert torch.equal(grid, before)


def test_a_name_that_is_wrong_or_lacks_its_steps_stops() -> None:
    grid = grid_of(1)
    with pytest.raises(ValueError, match="q1 is not a scheme"):
        restored("q1", grid)
    with pytest.raises(ValueError, match="needs its steps"):
        restored("Qc", grid)
    steps = torch.full((768,), 0.05)
    exact = schemes(steps)["Qc"]
    assert torch.equal(restored("Qc", grid, steps), exact.decode(exact.encode(grid)))
