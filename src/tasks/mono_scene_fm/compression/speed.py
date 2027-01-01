"""How fast the grids of E037 come back: from the bytes in RAM to BF16 on a device.

python -m src.tasks.mono_scene_fm.compression.speed GRID --steps STEPS --output FILE \
    --device cuda --lossless QL-zstd1-bytes-channel

The CPU unpacks the lossless ones with some threads. Everything else happens on the device.
Every number is a median of ``REPEATS`` after one that does not count.
"""

from __future__ import annotations

import argparse
import os
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median

import pyarrow as pa  # type: ignore[import-untyped]
import torch
from safetensors.torch import load_file

from src.utils.io import save_json

from ..features.inputs import Row
from .lossless import Lossless, orders
from .measure import read
from .schemes import schemes

REPEATS = 3
THREADS = (1, 2, 4, 6)


def timed(function: Callable[[], object], device: torch.device) -> Row:
    """GB/s are of BF16, and are added later."""
    seconds = []
    for _ in range(REPEATS + 1):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        begin = time.monotonic()
        function()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        seconds.append(time.monotonic() - begin)
    return dict(seconds=median(seconds[1:]), all_seconds=seconds[1:])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("grid", type=Path)
    parser.add_argument("--steps", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", type=torch.device, required=True)
    parser.add_argument("--lossless", nargs="+", choices=sorted(orders()), default=[])
    args = parser.parse_args()
    device: torch.device = args.device
    on_gpu = device.type == "cuda"
    grid = read(args.grid).contiguous()
    shape, size = tuple(grid.shape), grid.nbytes
    everything = dict(schemes(load_file(args.steps)["steps"])) if on_gpu else {}
    found: Row = {}

    def note(name: str, row: Row) -> None:
        row["gb_per_second"] = size / row["seconds"] / 1e9
        found[name] = row
        print(f"{name:40s} {row['gb_per_second']:8.2f} GB/s", flush=True)

    if on_gpu:
        pinned = grid.pin_memory()
        note("Q0 to the device", timed(lambda: pinned.to(device), device))
    for name, scheme in everything.items():
        parts = {k: v.pin_memory() for k, v in scheme.encode(grid).items()}
        note(
            f"{name} to the device",
            timed(lambda p=parts: [v.to(device) for v in p.values()], device),  # type: ignore[misc]
        )
        there = {k: v.to(device) for k, v in parts.items()}
        torch.cuda.reset_peak_memory_stats(device)
        before = torch.cuda.memory_allocated(device)
        row = timed(lambda s=scheme, p=there: s.decode(p), device)  # type: ignore[misc]
        row["peak_bytes"] = torch.cuda.max_memory_allocated(device) - before
        note(name, row)
    for name in args.lossless:
        scheme = orders()[name]
        parts = scheme.encode(grid)
        out = torch.empty(size, dtype=torch.uint8, pin_memory=on_gpu)
        for threads in THREADS:
            with ThreadPoolExecutor(threads) as pool:
                function = _unpack(scheme, parts, out, pool)
                note(f"{name}, {threads} threads", timed(function, torch.device("cpu")))
        there_bytes = out.to(device)
        note(
            f"{name}, join",
            timed(lambda s=scheme, b=there_bytes: s.join(b, shape), device),  # type: ignore[misc]
        )
    save_json(
        dict(
            grid=args.grid.stem,
            bf16_bytes=size,
            device=torch.cuda.get_device_name(device) if on_gpu else "cpu",
            load_average=os.getloadavg(),
            versions=dict(torch=torch.__version__, pyarrow=pa.__version__),
            torch_threads=torch.get_num_threads(),
            rows=found,
        ),
        args.output,
    )


def _unpack(
    scheme: Lossless,
    parts: dict[str, torch.Tensor],
    out: torch.Tensor,
    pool: ThreadPoolExecutor,
) -> Callable[[], object]:
    return lambda: scheme.unpack(parts, out, pool)


if __name__ == "__main__":
    main()
