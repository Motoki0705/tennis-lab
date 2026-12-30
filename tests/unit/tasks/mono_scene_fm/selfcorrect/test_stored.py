"""Whether the features of the training are the stored ones, and else how far away."""

import pytest
import torch

from src.tasks.mono_scene_fm.selfcorrect.stored import difference


@pytest.fixture
def grid():
    rng = torch.Generator().manual_seed(0)
    return torch.randn(3, 2, 4, 768, generator=rng).bfloat16()


def test_the_same_bits_pass_and_say_so(grid):
    assert difference(grid.clone(), grid) == dict(
        same_bits=True,
        largest_relative_difference=0.0,
        median_relative_difference=0.0,
    )


def test_a_single_bit_is_a_difference_of_its_token(grid):
    """The length of it against that of its own token, not against the others."""
    token = grid[1, 0, 2]
    token *= 0.125  # exact in BF16
    other = grid.clone()
    other[1, 0, 2, 5] = torch.nextafter(token[5], torch.tensor(9.0).bfloat16())
    found = difference(other, grid)
    step = float(other[1, 0, 2, 5]) - float(token[5])
    assert not found["same_bits"] and found["median_relative_difference"] == 0
    assert found["largest_relative_difference"] == pytest.approx(
        step / float(token.float().norm())
    )


def test_a_zero_with_another_sign_is_not_the_same(grid):
    grid[0, 0, 0, 0] = 0
    other = grid.clone()
    other[0, 0, 0, 0] = -0.0
    found = difference(other, grid)
    assert not found["same_bits"] and found["largest_relative_difference"] == 0


def test_values_that_are_no_numbers_have_no_distance(grid):
    broken = grid.clone()
    broken[0, 0, 0, 0] = float("nan")
    found = difference(broken, grid)
    assert not found["same_bits"] and found["largest_relative_difference"] is None


def test_another_shape_or_type_stops(grid):
    with pytest.raises(ValueError, match="stored"):
        difference(grid[:2], grid)
    with pytest.raises(ValueError, match="stored"):
        difference(grid.float(), grid)
