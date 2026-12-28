"""Which grids go where, and what stops the job before it reads any of them."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import pytest
import torch

from src.tasks.mono_scene_fm.allmatch import placement
from src.tasks.mono_scene_fm.allmatch.placement import Loading, require_gpu, split
from src.tasks.mono_scene_fm.training.disk import DiskGrid, SharedDisk
from src.tasks.mono_scene_fm.training.features import FeatureFile

GRID = 244140 * 2048  # elements: whole pages, and 1.3 kB less than 1 GB


def test_the_plan_leaves_six_gigabytes_of_the_job_free() -> None:
    """500 grids of 1 GB. The run needs 8 GB, three buffers and one for validation, the
    producer 4 GB."""
    on_gpu, in_ram, on_disk = split([GRID] * 500, validation=GRID)
    assert len(on_gpu) == 48
    assert len(in_ram) + 4 + 8 + 3 + 1 == 250  # of the 256 GB of the job
    # Ties follow the order of the inputs.
    assert [*on_gpu, *in_ram, *on_disk] == list(range(500))


def test_the_largest_go_to_the_gpu_and_the_smallest_stay() -> None:
    rng = random.Random(0)
    sizes = [rng.randrange(1, 2 * GRID) for _ in range(640)]
    on_gpu, in_ram, on_disk = parts = split(sizes, validation=GRID)
    assert sorted(sum(parts, [])) == list(range(640))
    assert all(part == sorted(part) for part in parts)
    assert min(sizes[i] for i in on_gpu) >= max(sizes[i] for i in in_ram)
    assert min(sizes[i] for i in in_ram) >= max(sizes[i] for i in on_disk)

    def gigabytes(part: list[int]) -> float:
        return sum(2 * sizes[i] for i in part) / 1e9

    # Both are full: one grid more would not fit, with the buffers that it leaves.
    assert 46 < gigabytes(on_gpu) <= 48
    buffers = 3 * 2 * max(sizes[i] for i in on_disk) / 1e9 + 1
    assert 250 - 2 < gigabytes(in_ram) + 4 + 8 + buffers <= 250


def test_little_room_for_everything_and_none_for_the_buffers() -> None:
    assert split([3, 2, 1], 1, gpu=0) == ([], [0, 1, 2], [])
    assert split([3, 2, 1], 1, gpu=6) == ([0], [1, 2], [])
    # RAM for the processes and four buffers, and for not a single grid.
    assert split([GRID] * 9, GRID, gpu=0, ram=16 * 10**9)[2] == list(range(9))
    with pytest.raises(MemoryError, match="buffers alone need"):
        split([GRID] * 9, GRID, gpu=0, ram=15 * 10**9)


def test_a_gpu_without_room_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    cuda = torch.device("cuda:0")
    free = 72 * 10**9
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _: (free, 86 * 10**9))
    monkeypatch.setenv("PYTORCH_ALLOC_CONF", "expandable_segments:False")
    require_gpu(48 * 10**9, cuda)
    with pytest.raises(MemoryError, match="72000000000 free"):
        require_gpu(48 * 10**9 + 1, cuda)
    monkeypatch.setenv("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    with pytest.raises(ValueError, match="without expandable_segments"):
        require_gpu(48 * 10**9, cuda)


def test_the_loading_says_how_fast_it_is(
    monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    grid = DiskGrid(FeatureFile(Path("x"), (10, 1000), "0"), b"", SharedDisk())
    monkeypatch.setattr(placement, "load", lambda *_: None)
    monkeypatch.setattr(placement, "SHOWN", 50000)
    loading = Loading(7 * grid.nbytes)
    for _ in range(7):
        loading(grid, torch.empty(0))
    # After 60 of the 140 kB, after 120, and at the end.
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 3 and all("MB/s" in line for line in lines)
