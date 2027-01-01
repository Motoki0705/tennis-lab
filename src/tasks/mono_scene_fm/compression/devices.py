"""Does a scheme give the same bits on the GPU as on the CPU?

The sample of E037 was measured on the CPU, and a training would decode on the GPU.

python -m src.tasks.mono_scene_fm.compression.devices GRID... --output FILE \
    [--schemes NAME...] [--steps FILE]

A grid is a file of ``selfcorrect.gradients``. Needs one GPU.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import Tensor

from src.utils.io import save_json

from ..features.inputs import Row
from .measure import compared, read
from .restored import restored
from .schemes import schemes

# The bytes of this one pass every way in which ``Lossless`` puts them together.
WITHOUT_LOSS = "QL-zstd1-exponent-channel-change"


def on_both(
    name: str, grid: Tensor, device: torch.device, steps: Tensor | None = None
) -> Row:
    """``grid`` is on the CPU, where the scheme runs first. The differences are those of
    what comes out on ``device``."""
    here = restored(name, grid, steps)
    there = restored(name, grid.to(device), steps).cpu()
    a, b = (x.view(torch.int16) for x in (there, here))
    between, loss = (
        compared(x, y)["relative"] for x, y in ((there, here), (here, grid))
    )
    return dict(
        same_bits=torch.equal(a, b),
        different_numbers=float((a != b).double().mean()),
        largest_relative_difference=float(between.max()),
        # The same of the scheme itself, to see whether that is much.
        largest_relative_loss=float(loss.max()),
    )


def main(arguments: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("grids", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--schemes", nargs="+")
    parser.add_argument("--steps", type=Path, help="those of Qc")
    args = parser.parse_args(arguments)
    steps = None if args.steps is None else load_file(args.steps)["steps"]
    names = args.schemes or [
        name
        for name in (*schemes(torch.ones(768)), WITHOUT_LOSS)
        if name != "Qc" or steps is not None
    ]
    device = torch.device("cuda:0")
    found = {
        path.stem: {name: on_both(name, read(path), device, steps) for name in names}
        for path in args.grids
    }
    gpu = torch.cuda.get_device_name(device)
    save_json(dict(gpu=gpu, torch=str(torch.__version__), grids=found), args.output)
    for grid, rows in found.items():
        for name, row in rows.items():
            print(grid, name, *(f"{v:.3g}" for v in row.values()))


if __name__ == "__main__":
    main()
