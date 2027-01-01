"""What E037 relies on: the codes give back the numbers they stand for, in their place."""

from __future__ import annotations

import math

import pytest
import torch
from torch import Tensor

from src.tasks.mono_scene_fm.compression.schemes import (
    PATCHES,
    Best,
    Even,
    Fitted,
    Float8,
    Grouped,
    PerChannel,
    WithLargest,
    channels,
    hadamard,
    lloyd_max,
    random_rotation,
    repack,
    schemes,
)

WIDTH = 256
SHAPE = (17, 4, 16, WIDTH)  # one grid more than are encoded at once
NAMES = sorted(schemes(torch.ones(WIDTH), WIDTH))


def some_grid(shape: tuple[int, ...] = SHAPE) -> Tensor:
    """Every channel has a size of its own, and one of them is far out."""
    rng = torch.Generator().manual_seed(3)
    grid = torch.randn(shape, generator=rng) * torch.linspace(0.2, 2, shape[-1])
    grid[..., 5] += 30
    return grid.to(torch.bfloat16)


def error(found: Tensor, grid: Tensor) -> float:
    return float((found.float() - grid.float()).norm() / grid.float().norm())


def rmse(coder: Even, group: Tensor) -> float:
    return float((coder.decode(*coder.encode(group)) - group).square().mean().sqrt())


@pytest.mark.parametrize("name", NAMES)
def test_every_scheme_gives_back_the_grid(name: str) -> None:
    grid = some_grid()
    steps = grid.float().abs().amax((0, 1, 2)) / 127
    scheme = schemes(steps, WIDTH)[name]
    parts = scheme.encode(grid)
    found = scheme.decode(parts)
    assert found.shape == grid.shape and found.dtype == torch.bfloat16
    # A wrong place or sign is an error of about 1, and BF16 alone is one of 0.002.
    limit = 0.04 if name in ("F8", "N7", "I7") else 0.02
    assert error(found, grid) < limit
    if name in ("Qf", "Qc"):
        return
    # The same numbers, whatever else was encoded beside them.
    alone = scheme.decode(scheme.encode(grid[16:]))
    assert torch.equal(alone, found[16:])


def test_groups_of_the_issue() -> None:
    """The two groups worked out in #5088, where the rotation helps and where it hurts."""
    far, flat = torch.full((32,), 0.02), torch.ones(32)
    far[0], flat[0] = 8, 0.99
    plain, mixed = Even(), Even(rotation=hadamard(32))
    assert rmse(plain, far) == pytest.approx(0.019685, rel=0.01)
    # The issue has an exact step. In FP16 this one gives 0.00536.
    assert rmse(mixed, far) == pytest.approx(0.005069, rel=0.06)
    assert rmse(plain, flat) == pytest.approx(0.000376, rel=0.05)
    assert rmse(mixed, flat) == pytest.approx(0.001740, rel=0.05)
    both = torch.stack((far, flat)).repeat(4, 1).view(1, 1, 1, 256).to(torch.bfloat16)
    best = Best(channels(32), (plain, mixed))
    parts = best.encode(both)
    assert best.chosen(parts).flatten().tolist() == [1, 0] * 4


def test_rotations_keep_lengths() -> None:
    for turn in (hadamard(32), random_rotation(32), random_rotation(768)):
        assert torch.allclose(turn @ turn.mT, torch.eye(len(turn)), atol=2e-6)
    assert hadamard(4).tolist() == [
        [0.5, 0.5, 0.5, 0.5],
        [0.5, -0.5, 0.5, -0.5],
        [0.5, 0.5, -0.5, -0.5],
        [0.5, -0.5, -0.5, 0.5],
    ]
    with pytest.raises(ValueError, match="No such transform"):
        hadamard(24)


def test_values_for_the_codes() -> None:
    """Those that TurboQuant gives for many dimensions, and nearly those of a normal
    distribution with 256 levels: an error of pi sqrt(3) / 2 / 256^2."""
    size = 4096
    two, four = (lloyd_max(size, n) * size**0.5 for n in (2, 4))
    assert two[1] == pytest.approx(math.sqrt(2 / math.pi), rel=1e-3)
    assert four[2:].tolist() == pytest.approx([0.453, 1.51], rel=3e-3)
    assert four.tolist() == pytest.approx((-four.flip(0)).tolist())
    rng = torch.Generator().manual_seed(0)
    x = torch.randn(2000, 768, generator=rng)
    fitted = Fitted(768)
    found = fitted.decode(*fitted.encode(x))
    expected = math.sqrt(math.pi * math.sqrt(3) / 2) / 256
    assert error(found, x) == pytest.approx(expected, rel=0.05)


def test_packed_bits() -> None:
    first, second = torch.zeros(2, 8, dtype=torch.uint8)
    first[0], second[1] = 1, 1
    assert repack(first, 7, 8).tolist() == [1, 0, 0, 0, 0, 0, 0]
    assert repack(second, 7, 8).tolist() == [128, 0, 0, 0, 0, 0, 0]
    assert repack(torch.full((8,), 127), 7, 8).tolist() == [255] * 7
    for bits in (1, 2, 7):
        rng = torch.Generator().manual_seed(bits)
        codes = torch.randint(0, 2**bits, (3, 32), generator=rng)
        packed = repack(codes, bits, 8)
        assert packed.shape == (3, 4 * bits)
        assert torch.equal(repack(packed, 8, bits), codes.to(torch.uint8))


def test_sizes() -> None:
    """Bytes of all parts for a number of the grid, as E037 has them in bits."""
    grid = torch.randn(1, 4, 8, 768).to(torch.bfloat16)
    expected = {
        "Q1": 8.5,
        "Q1-G64": 8.25,
        "Q1-P": 8.5,
        "Qc": 8 + 64 / grid.numel(),  # the count of what was too large
        "Qf": 8 + 768 * 16 / grid.numel(),
        "Q2": 8.5,
        "Q3-32": 8.5,
        "Q3-768": 8 + 16 / 768,
        "Q3-u-32": 8.5,
        "Q3-u-768": 8 + 16 / 768,
        "Q4": 8.5 + 2 / 32,
        "Q4-2": 8.5 + 1 / 32,
        "F8": 8.5,
        "Q1-o": 9,
        "I7": 7.5,
        "N7": 7 + 16 / 768,
    }
    found = {}
    for name, scheme in schemes(torch.ones(768)).items():
        parts = scheme.encode(grid).values()
        found[name] = sum(x.nbytes for x in parts) * 8 / grid.numel()
    assert found == pytest.approx(expected)


def test_groups_are_neighbours() -> None:
    """One large number spoils only its own group."""
    grid = torch.ones(1, 8, 16, 64).to(torch.bfloat16)
    grid[0, 5, 9, 40] = 10_000  # so large that a 1 beside it is lost
    lost = Grouped(channels(32), Even())
    wrong = (lost.decode(lost.encode(grid)) == 0).nonzero()
    assert wrong[:, :3].unique(dim=0).tolist() == [[0, 5, 9]]
    assert wrong[:, 3].tolist() == [c for c in range(32, 64) if c != 40]
    lost = Grouped(PATCHES, Even())
    wrong = (lost.decode(lost.encode(grid)) == 0).nonzero()
    assert wrong[:, 3].unique().tolist() == [40] and len(wrong) == 31
    assert wrong[:, 1].unique().tolist() == [4, 5, 6, 7]
    assert wrong[:, 2].unique().tolist() == list(range(8, 16))
    kept = WithLargest(channels(32))
    found = kept.decode(kept.encode(grid))
    assert error(found, grid) < 1e-4 and found[0, 5, 9, 39] == 1


@pytest.mark.parametrize("name", NAMES)
def test_zero_and_tiny_numbers(name: str) -> None:
    grid = torch.zeros(1, 4, 8, WIDTH, dtype=torch.bfloat16)
    grid[0, 1] = 1e-30  # below the numbers of FP16
    grid[0, 2] = 1.0
    scheme = schemes(torch.full((WIDTH,), 1 / 127), WIDTH)[name]
    found = scheme.decode(scheme.encode(grid))
    assert (found[0, 0] == 0).all() and (found[0, 1].abs() <= 1.01e-30).all()
    if name != "Q1-P":  # where all three rows are in one group
        assert error(found[0, 2], grid[0, 2]) < 0.03
    else:
        assert torch.equal(found[0, 2], grid[0, 2])


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("value", [math.nan, math.inf])
def test_numbers_that_are_not_finite_are_refused(name: str, value: float) -> None:
    grid = some_grid((2, 4, 8, WIDTH))
    grid[1, 3, 7, WIDTH - 1] = value
    with pytest.raises(ValueError, match="not finite"):
        schemes(torch.ones(WIDTH), WIDTH)[name].encode(grid)


def test_grids_that_do_not_fit_are_refused() -> None:
    even = Grouped(channels(32), Even())
    with pytest.raises(ValueError, match="Expected BF16"):
        even.encode(torch.zeros(1, 4, 8, 64))
    with pytest.raises(RuntimeError, match="unflatten"):
        even.encode(torch.zeros(1, 4, 8, 48, dtype=torch.bfloat16))
    with pytest.raises(RuntimeError, match="unflatten"):
        Grouped(PATCHES, Even()).encode(torch.zeros(1, 4, 6, 64, dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="too large for FP16"):
        even.encode(torch.full((1, 1, 1, 32), 1e30, dtype=torch.bfloat16))


def test_numbers_beyond_the_steps_are_counted() -> None:
    grid = torch.ones(1, 1, 2, 4, dtype=torch.bfloat16)
    grid[0, 0, 1] = torch.tensor([2.0, -3.0, 1.0, 0.5])
    scheme = PerChannel(torch.full((4,), 1 / 127))
    parts = scheme.encode(grid)
    assert parts["beyond"].tolist() == [2]
    found = scheme.decode(parts)[0, 0, 1]
    assert found.tolist() == pytest.approx([1, -1, 1, 0.5], abs=0.005)
    with pytest.raises(ValueError, match="needs a step"):
        PerChannel(torch.tensor([1.0, 0.0]))


def test_float8_has_the_largest_number() -> None:
    group = torch.tensor([448.0, -448, 1, 1.0625, 0.01, 0])
    found = Float8().decode(*Float8().encode(group))
    # Three bits after the first one: 1 and 1.125 are neighbours.
    assert found[:3].tolist() == [448, -448, 1] and found[3] in (1, 1.125)
    assert found[4] == pytest.approx(0.01, rel=0.07) and found[5] == 0
