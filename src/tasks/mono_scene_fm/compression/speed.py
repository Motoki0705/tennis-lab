"""How fast the schemes of E037 are on one device, from bytes in RAM to BF16 on the device.

python -m src.tasks.mono_scene_fm.compression.speed GRID --steps STEPS --output FILE \
    --device cuda --lossy Q1 Q2 --lossless QL-zstd1-bytes-channel

The CPU unpacks the lossless ones with some threads, and the device joins their bytes.
Every number is a median of ``REPEATS`` after one that does not count. On a GPU the grid is
also compared with the one that the CPU decodes.
"""

from __future__ import annotations

import argparse
import os
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from statistics import median

import pyarrow as pa  # type: ignore[import-untyped]
import torch
from safetensors.torch import load_file
from torch import Tensor

from src.utils.io import save_json

from ..features.inputs import Row
from .lossless import orders
from .measure import read
from .schemes import Parts, schemes

REPEATS = 3
THREADS = (1, 2, 4, 6)


def timed(function: Callable[[], object], size: int, device: torch.device) -> Row:
    """``size`` is that of the BF16 grid, whatever the function reads or writes."""
    seconds = []
    for _ in range(REPEATS + 1):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        begin = time.monotonic()
        function()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        seconds.append(time.monotonic() - begin)
    middle = median(seconds[1:])
    return dict(seconds=seconds[1:], gb_per_second=size / middle / 1e9)


def moved(parts: Parts, device: torch.device) -> Parts:
    return {name: value.to(device) for name, value in parts.items()}


def apart(found: Tensor, expected: Tensor) -> Row:
    """Two decoded grids on the CPU."""
    a, b = found.float(), expected.float()
    return dict(
        share_of_numbers=float((a != b).double().mean()),
        largest_relative=float(((a - b).norm(dim=-1) / b.norm(dim=-1)).max()),
    )


def lossy(grid: Tensor, steps: Tensor, names: list[str], device: torch.device) -> Row:
    found: Row = {}
    there, known = grid.to(device), schemes(steps)
    for name in names:
        scheme = known[name]
        encode = partial(scheme.encode, there)
        row: Row = dict(encode=timed(encode, grid.nbytes, device))
        parts = scheme.encode(grid)
        on_device = moved(parts, device)
        row["decode"] = timed(partial(scheme.decode, on_device), grid.nbytes, device)
        if device.type == "cuda":
            pinned = {k: v.pin_memory() for k, v in parts.items()}
            row["copy"] = timed(partial(moved, pinned, device), grid.nbytes, device)
            row["beside_cpu"] = apart(
                scheme.decode(on_device).cpu(), scheme.decode(parts)
            )
        found[name] = row
        print(f"{name:10s} {row['decode']['gb_per_second']:8.2f} GB/s", flush=True)
    return found


def lossless(grid: Tensor, names: list[str], device: torch.device) -> Row:
    found: Row = {}
    cpu, size = torch.device("cpu"), grid.nbytes
    for name in names:
        scheme = orders()[name]
        row: Row = dict(encode=timed(partial(scheme.encode, grid), size, cpu))
        parts = scheme.encode(grid)
        out = torch.empty(size, dtype=torch.uint8, pin_memory=device.type == "cuda")
        for threads in THREADS:
            with ThreadPoolExecutor(threads) as pool:
                function = partial(scheme.unpack, parts, out, pool)
                row[f"unpack_{threads}"] = timed(function, size, cpu)
        join = partial(scheme.join, out.to(device), tuple(grid.shape))
        row["join"] = timed(join, size, device)
        if not torch.equal(join().cpu().view(torch.int16), grid.view(torch.int16)):
            raise ValueError(f"{name}: not the same bits")
        found[name] = row
        speeds = (row[f"unpack_{n}"]["gb_per_second"] for n in THREADS)
        print(name, *(f"{x:.2f}" for x in speeds), "GB/s", flush=True)
    return found


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("grid", type=Path)
    parser.add_argument("--steps", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", type=torch.device, required=True)
    parser.add_argument("--lossy", nargs="+", default=[])
    parser.add_argument("--lossless", nargs="+", choices=sorted(orders()), default=[])
    args = parser.parse_args()
    device: torch.device = args.device
    grid = read(args.grid).clone(memory_format=torch.contiguous_format)
    begin = os.getloadavg()
    found: Row = dict(
        grid=args.grid.stem,
        bf16_bytes=grid.nbytes,
        device=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        versions=dict(torch=torch.__version__, pyarrow=pa.__version__),
        torch_threads=torch.get_num_threads(),
        lossy=lossy(grid, load_file(args.steps)["steps"], args.lossy, device),
        lossless=lossless(grid, args.lossless, device),
    )
    if device.type == "cuda":
        pinned = grid.pin_memory()
        found["copy_of_bf16"] = timed(partial(pinned.to, device), grid.nbytes, device)
    save_json(found | dict(load_average=[begin, os.getloadavg()]), args.output)


if __name__ == "__main__":
    main()
