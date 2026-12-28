"""When the features of the training count as the stored ones."""

import pytest
import torch

from src.tasks.mono_scene_fm.selfcorrect.stored import LIMIT, difference


@pytest.fixture
def grid():
    rng = torch.Generator().manual_seed(0)
    return torch.randn(3, 2, 4, 768, generator=rng).bfloat16()


def test_the_same_bits_pass_and_say_so(grid):
    assert difference(grid.clone(), grid) == dict(
        same_bits=True,
        largest_relative_difference=0.0,
        median_relative_difference=0.0,
        passed=True,
    )


def test_one_token_alone_decides(grid):
    """The length of its difference against its own length, not against the others."""
    grid[1, 0, 2] *= 0.125  # exact in BF16, as are the changes below
    for part, passed in ((1 / 128, True), (1 / 64, False)):
        other = grid.clone()
        token = torch.zeros(768)
        token[5] = float(grid[1, 0, 2].float().norm()) * part
        other[1, 0, 2] = grid[1, 0, 2]
        other[1, 0, 2, 5] = 0
        base = grid.clone()
        base[1, 0, 2, 5] = 0
        other[1, 0, 2, 5] = token[5]
        found = difference(other, base)
        assert found["largest_relative_difference"] == pytest.approx(part, rel=0.02)
        assert found["median_relative_difference"] == 0 and not found["same_bits"]
        assert found["passed"] is passed
    assert 1 / 128 < LIMIT == 0.01 < 1 / 64


def test_rounding_passes_and_values_that_are_no_numbers_do_not(grid):
    exact = grid.float()
    noise = 1 + 2**-9 * torch.sign(torch.randn(exact.shape))
    assert difference((exact * noise).bfloat16(), grid)["passed"]
    broken = grid.clone()
    broken[0, 0, 0, 0] = float("nan")
    found = difference(broken, grid)
    assert not found["passed"] and found["largest_relative_difference"] is None


def test_another_shape_or_type_stops(grid):
    with pytest.raises(ValueError, match="stored"):
        difference(grid[:2], grid)
    with pytest.raises(ValueError, match="stored"):
        difference(grid.float(), grid)
