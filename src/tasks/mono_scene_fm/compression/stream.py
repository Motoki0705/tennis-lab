"""What the decoding costs an update, on the way that a training has: ``pinned_prefetch``
copies and decodes the next grid on a stream of its own while the GPU computes.

    python -m src.tasks.mono_scene_fm.compression.stream GRID --output FILE

GRID is a BF16 file of at least ``max(LENGTHS)`` steps. In place of an update are products
of matrices that take as long as an update that draws nothing, in long or in short
kernels, or nothing at all. The seconds between two events of a stream hold what other
streams do in between, so those of a decoding grow with the kernels beside it. What counts
is how much longer the updates take than with BF16.
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Callable
from pathlib import Path
from statistics import median

import torch
from torch import Tensor

from src.utils.io import save_json

from ..features.inputs import Row
from ..training.data import Example
from ..training.prefetch import pinned_prefetch
from . import schemes
from .measure import read
from .packed import Packed
from .restored import restored
from .schemes import kept

LENGTHS = (45, 145, 528)  # steps of 2.06 MB and of two frames
WORK = {"nothing": 0, "short kernels": 1024, "long kernels": 4096}  # matrices
Compute = Callable[[], None]
PIECES = (16, 64)  # grids that are decoded at once
TURNS, FIRST = 12, 2  # updates, and how many of them do not count


def flat(packed: Packed, grid: Tensor) -> Tensor:
    """The bytes of the file, without its header, pinned."""
    parts = kept(packed.scheme).encode(grid)
    raw = [parts[n].contiguous().view(-1).view(torch.uint8) for n in packed.names()]
    return torch.cat(raw).view(torch.bfloat16).cpu().pin_memory()


def length_of_update(steps: int) -> float:
    """Seconds of one that draws nothing, by the line that ``waiting.replay`` has found."""
    return 0.121 + 0.000717 * 2 * steps


def work(size: int, seconds: float, device: torch.device) -> tuple[Compute, Row]:
    """As many products as take these seconds on a GPU that does nothing else."""
    if not size:
        return lambda: None, dict(kernels=0)
    a = torch.randn(size, size, device=device)
    out = torch.empty_like(a)

    def products(count: int) -> float:
        start = time.monotonic()
        for _ in range(count):
            torch.mm(a, a, out=out)
        torch.cuda.current_stream(device).synchronize()
        return time.monotonic() - start

    products(20)
    each = products(200) / 200
    count = round(seconds / each)

    def compute() -> None:
        products(count)

    return compute, dict(kernels=count, kernel_seconds=each)


def example(grid: Tensor, scheme: str) -> Example:
    row = dict(clip="a", camera="b")
    if scheme == "BF16":
        return Example(row, {}, {}, grid.cpu().pin_memory())
    packed = Packed(scheme, tuple(grid.shape), "")
    empty = torch.empty(grid.shape, dtype=torch.bfloat16, device="meta")
    return Example(row, {}, {}, empty, packed=packed, codes=flat(packed, grid))


def updates(grid: Tensor, scheme: str, pieces: int, compute: Compute) -> Row:
    schemes.AT_ONCE = pieces
    expected = grid if scheme == "BF16" else restored(scheme, grid)
    given = example(grid, scheme)
    torch.cuda.reset_peak_memory_stats(grid.device)
    marks, waits, copies, decodes, same = [time.monotonic()], [], [], [], True
    steps = pinned_prefetch([given], [0] * TURNS, grid.device)
    for turn, (sample, waited, copied, _, info) in enumerate(steps):
        compute()
        marks.append(time.monotonic())
        waits.append(waited)
        copies.append(copied)
        decodes.append(info.get("decode_seconds", 0.0))
        if turn == TURNS - 1:
            assert isinstance(sample.features, Tensor)
            same = torch.equal(
                sample.features.view(torch.int16), expected.view(torch.int16)
            )
    # The last update has no copy and no decoding beside it.
    seconds = [b - a for a, b in zip(marks, marks[1:], strict=False)][FIRST:-1]
    return dict(
        update_seconds=median(seconds),
        mean_update_seconds=sum(seconds) / len(seconds),
        wait_seconds=median(waits[FIRST:]),
        copy_seconds=median(copies[FIRST:]),
        decode_seconds=median(decodes[FIRST:]),
        same_bits=same,
        peak_allocated=torch.cuda.max_memory_allocated(grid.device),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("grid", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    device = torch.device("cuda:0")
    whole = read(args.grid)
    if len(whole) < max(LENGTHS):
        raise ValueError(f"{args.grid}: {len(whole)} steps, {max(LENGTHS)} needed")
    rows, loads = [], {}
    cases = [("BF16", 16)] + [(s, n) for s in ("Q1", "Q2") for n in PIECES]
    for name, size in WORK.items():
        for length in LENGTHS:
            compute, load = work(size, length_of_update(length), device)
            loads[f"{name}, {length} steps"] = load
            grid = whole[:length].to(device)
            for scheme, pieces in cases:
                found = updates(grid, scheme, pieces, compute)
                row = dict(
                    beside=name, mb=grid.nbytes / 1e6, scheme=scheme, pieces=pieces
                )
                rows.append(row | found)
                shown = {k: round(float(v), 4) for k, v in found.items()}
                print(*row.values(), shown, flush=True)
    about = dict(device=torch.cuda.get_device_name(device), torch=torch.__version__)
    save_json(dict(**about, work=loads, rows=rows), args.output)
    if not all(row["same_bits"] for row in rows):
        raise SystemExit("Not the bits that the schemes give back")


if __name__ == "__main__":
    main()
