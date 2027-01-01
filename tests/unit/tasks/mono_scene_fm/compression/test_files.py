"""The lossless orders give back every bit, and a file that is not right stops."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
import torch
from torch import Tensor

from src.tasks.mono_scene_fm.compression.lossless import (
    Lossless,
    orders,
)
from src.tasks.mono_scene_fm.compression.schemes import Even, Grouped, channels
from src.tasks.mono_scene_fm.compression.store import (
    decoded,
    header,
    load,
    save,
)
from src.tasks.mono_scene_fm.redraw.flip import flip_frames

SOURCE = "0" * 64


def bits(grid: Tensor) -> Tensor:
    return grid.contiguous().view(torch.int16)


def grid_of(frames: int) -> Tensor:
    """Neither side is as long as another one, and there is a negative zero."""
    rng = torch.Generator().manual_seed(1)
    grid = torch.randn(frames, 3, 5, 7, generator=rng).to(torch.bfloat16) * 9
    grid[-1, 2, 4, 6], grid[0, 0, 0, 1] = -0.0, 1e-39  # and one without a leading bit
    return grid


@pytest.mark.parametrize("name", sorted(orders()))
def test_every_order_keeps_every_bit(name: str) -> None:
    grid = grid_of(19)  # two whole pieces and a part of one
    scheme = orders()[name]
    parts = scheme.encode(grid)
    assert torch.equal(bits(scheme.decode(parts)), bits(grid))
    with ThreadPoolExecutor(3) as pool:
        together = scheme.unpack(parts, pool=pool)
    assert torch.equal(together, scheme.unpack(parts))


def test_smooth_channels_take_less() -> None:
    """A channel that hardly changes: in the order of the channels nothing is left of it."""
    grid = torch.arange(1.0, 65).repeat(8, 4, 8, 1).to(torch.bfloat16)
    parts = Lossless(1).encode(grid)
    assert len(parts["packed"]) < 0.05 * grid.nbytes


def test_damaged_bytes_stop() -> None:
    scheme = Lossless(1)
    parts = scheme.encode(grid_of(9))
    with pytest.raises(ValueError, match="disagree"):
        scheme.unpack(parts | dict(sizes=parts["sizes"][:-1]))
    moved = parts["sizes"] + torch.tensor([1, -1, 0, 0])
    with pytest.raises(OSError, match="ZSTD"):
        scheme.unpack(parts | dict(sizes=moved))
    with pytest.raises(ValueError, match="not finite"):
        scheme.encode(grid_of(2) * float("inf"))


def test_a_file_is_what_it_says(tmp_path: Path) -> None:
    grid = torch.randn(2, 4, 8, 64).to(torch.bfloat16)
    scheme = Grouped(channels(32), Even())
    head = header("Q1", scheme, grid.shape, SOURCE)
    parts = scheme.encode(grid)
    path = tmp_path / "grid.safetensors"
    digest = save(path, head, parts)
    found = load(path, head, digest)
    assert torch.equal(decoded(scheme, found, head), scheme.decode(parts))
    for other in (
        header("Q2", scheme, grid.shape, SOURCE),
        header("Q1", scheme, (4, 2, 8, 64), SOURCE),
        header("Q1", scheme, grid.shape, "1" * 64),
    ):
        with pytest.raises(ValueError, match="expected"):
            load(path, other, digest)
    with pytest.raises(ValueError, match="expected"):
        decoded(scheme, found, head | dict(shape=[4, 2, 8, 64]))
    with pytest.raises(FileExistsError):
        save(path, head, parts)
    damaged = bytearray(path.read_bytes())
    damaged[-1] ^= 1
    path.write_bytes(damaged)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load(path, head, digest)


def test_mirrored_grid_keeps_its_places() -> None:
    """The mirrored video has files of its own. Its first column stays the first."""
    frames = torch.zeros(1, 448, 768, 3)
    frames[0, 0, 0] = 1
    assert flip_frames(frames)[0, 0, 767, 0] == 1
    grid = grid_of(2)
    scheme = Lossless(1)
    there = scheme.decode(scheme.encode(grid.flip(2)))
    assert torch.equal(bits(there.flip(2)), bits(grid))
