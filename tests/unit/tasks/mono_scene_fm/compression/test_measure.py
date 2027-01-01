"""The errors of E037, against numbers worked out by hand or from the exact values."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from numpy.typing import NDArray
from torch import Tensor

from src.tasks.mono_scene_fm.compression.measure import (
    by_region,
    compared,
    measure,
    of_channels,
    rounding,
)
from src.tasks.mono_scene_fm.compression.regions import Mask
from src.tasks.mono_scene_fm.compression.schemes import (
    Even,
    Grouped,
    Parts,
    PerChannel,
    Scheme,
    channels,
)
from src.tasks.mono_scene_fm.compression.tables import (
    region_error,
    share,
    write_sizes,
)


def test_errors_of_a_token() -> None:
    grid = torch.tensor([3.0, 4, 0, 0]).repeat(17, 1, 2, 1).to(torch.bfloat16)
    found = grid.clone()
    found[16, 0, 1] = torch.tensor([3.0, 4, 0, 1])
    values = compared(found, grid)
    assert values["relative"].shape == (17, 1, 2)
    assert values["relative"][16, 0, 1] == pytest.approx(1 / 5)
    assert values["mse"][16, 0, 1] == pytest.approx(1 / 4)
    assert values["cosine"][16, 0, 1] == pytest.approx(5 / 26**0.5)
    assert (values["relative"][:16] == 0).all() and values["relative"][16, 0, 0] == 0


def test_bad_ends_of_a_region() -> None:
    x: NDArray[np.float32] = np.arange(200, dtype=np.float32).reshape(1, 10, 20)
    first: Mask = np.zeros((1, 10, 20), bool)
    first[0, :5] = True  # 0 to 99
    where = dict(first=first, never=np.zeros((1, 10, 20), bool))
    found = by_region(dict(relative=x, cosine=x), where)
    assert found == dict(
        first=dict(tokens=100, relative=[49.5, 94.05, 99], cosine=[49.5, 4.95, 0])
    )


def test_expected_rounding_is_what_bf16_does() -> None:
    rng = torch.Generator().manual_seed(0)
    exact = torch.randn(2, 3, 4, 4096, generator=rng, dtype=torch.float64)
    grid = exact.to(torch.bfloat16)
    made = (grid.double() - exact).norm(dim=-1) / exact.norm(dim=-1)
    assert rounding(grid) == pytest.approx(made.numpy(), rel=0.05)
    assert rounding(torch.ones(1, 1, 1, 4, dtype=torch.bfloat16)) == pytest.approx(
        2**-7 / 12**0.5
    )


def test_channels() -> None:
    grid = torch.zeros(2, 1, 2, 3, dtype=torch.bfloat16)
    grid[..., 0], grid[0, 0, 0, 1], grid[1, 0, 1, 2] = -2, 4, 1
    found = of_channels(grid)
    assert found["mean"] == [-2, 1, 0.25] and found["rms"] == [2, 2, 0.5]
    assert found["largest"] == [2, 4, 1]
    assert found["largest_of_token"] == [0.75, 0.25, 0]


class Broken(PerChannel):
    def decode(self, parts: Parts) -> Tensor:
        found = super().decode(parts)
        found[0, 0, 0, 0] += 1
        return found


def test_a_file_for_every_scheme(tmp_path: Path) -> None:
    grid = torch.randn(3, 4, 8, 256).to(torch.bfloat16)
    where: dict[str, Mask] = {
        k: np.ones((3, 4, 8), bool) for k in ("all", "ball", "hands")
    }
    where["hands"][1:] = False
    kinds: dict[str, Scheme] = {
        "Q1": Grouped(channels(32), Even()),
        "Qc": PerChannel(torch.ones(256)),
    }
    row = dict(
        bf16_bytes=grid.nbytes, schemes=measure(grid, "0", where, kinds, tmp_path)
    )
    assert not list(tmp_path.iterdir())
    assert share([row], "Q1") == row["schemes"]["Q1"]["bytes"] / grid.nbytes > 0.53125
    regions = row["schemes"]["Q1"]["regions"]
    expected = max(regions[r]["relative"][1] for r in ("ball", "hands"))
    assert region_error([row], "Q1") == expected
    assert row["schemes"]["Qc"]["beyond"] == 0
    with pytest.raises(ValueError, match="not the same bits"):
        measure(grid, "0", where, {"QL": Broken()}, tmp_path)


def test_sizes_of_all_files(tmp_path: Path) -> None:
    """3 + 2 grids have taken 50 bytes, so a grid takes 10."""
    measured = [
        dict(frames=5, schemes=dict(Q1=dict(bytes=31))),
        dict(frames=4, schemes=dict(Q1=dict(bytes=19))),
    ]
    views = tmp_path / "views.csv"
    views.write_text("name,frames,feature_bytes\na-cam0,7,0\nb-cam1,2,0\n")
    write_sizes(measured, views, tmp_path / "sizes")
    assert (tmp_path / "sizes" / "Q1.csv").read_text().split() == [
        "name,mirrored,bytes",
        "a-cam0,0,40",
        "b-cam1,0,10",
        "a-cam0,1,40",
        "b-cam1,1,10",
    ]
