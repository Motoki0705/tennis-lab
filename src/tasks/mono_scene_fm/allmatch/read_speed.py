"""How fast one process gets feature files that are not in memory yet. No GPU.

Needs only numpy, so the server runs it from standard input, without a checkout:

    ssh meiji-ia 'nice "/hpc_share/$USER/main-4891/venv/bin/python" - run' \
        < src/tasks/mono_scene_fm/allmatch/read_speed.py

Every file is read once, by one method, and only if the page cache holds nearly none of
it. Nothing is evicted or written. It does not start while a job runs in the queues.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import mmap
import os
import struct
import subprocess
import time
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, TypeAlias

import numpy as np
from numpy.typing import NDArray

GB = 10**9
LIMIT = 60 * GB
BLOCK = 16 * 2**20
CHANNELS = 1664
Buffer: TypeAlias = NDArray[np.uint8]


def resident(path: Path) -> float:
    """Share of the pages of a file that are in memory."""
    size = path.stat().st_size
    pages = -(-size // mmap.PAGESIZE)
    seen: Buffer = np.zeros(pages, np.uint8)
    with (
        path.open("rb") as file,
        mmap.mmap(file.fileno(), size, prot=mmap.PROT_READ) as mapping,
    ):
        view = np.frombuffer(mapping, np.uint8)
        libc = ctypes.CDLL(None, use_errno=True)
        code = libc.mincore(
            ctypes.c_void_p(view.ctypes.data),
            ctypes.c_size_t(size),
            ctypes.c_void_p(seen.ctypes.data),
        )
        del view
    if code:
        raise OSError(ctypes.get_errno(), f"mincore({path})")
    return float((seen & 1).mean())


def mapped(path: Path, target: Buffer) -> int:
    """As training does: map the file and copy it into a fixed buffer."""
    source = np.memmap(path, np.uint8, "r")
    np.copyto(target[: len(source)], source)
    return len(source)


def direct(path: Path, target: Buffer) -> int:
    """Past the page cache. The kernel wants aligned addresses, offsets and lengths."""
    size, done = path.stat().st_size, 0
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECT)
    try:
        while done < size:
            count = os.preadv(descriptor, [target[done : done + BLOCK]], done)
            if count == 0:
                raise EOFError(path)
            done += count
    finally:
        os.close(descriptor)
    return size


def aligned(size: int) -> Buffer:
    size = -(-size // BLOCK) * BLOCK
    buffer = np.frombuffer(mmap.mmap(-1, size), np.uint8)
    buffer[:: mmap.PAGESIZE] = 0  # touch each page before the clock starts
    return buffer


METHODS: dict[str, tuple[Callable[[Path, Buffer], int], int]] = {
    "mapped, 1 thread": (mapped, 1),
    "direct, 1 thread": (direct, 1),
    "direct, 4 threads": (direct, 4),
}


def choose(
    files: Iterable[Path], share: int, count: int, cached: Callable[[Path], float]
) -> list[list[Path]]:
    """``count`` disjoint sets of cold files with up to ``share`` bytes each."""
    sets: list[list[Path]] = [[] for _ in range(count)]
    size = [0] * count
    for path in files:
        bytes_ = path.stat().st_size
        k = size.index(min(size))
        if size[k] + bytes_ > share:
            continue
        if cached(path) < 0.01:
            sets[k].append(path)
            size[k] += bytes_
    if any(not s for s in sets):
        raise ValueError("Too few files outside the page cache")
    return sets


def measure(paths: Sequence[Path], method: str) -> dict[str, Any]:
    read, threads = METHODS[method]
    largest = max(p.stat().st_size for p in paths)
    buffers = [aligned(largest) for _ in range(threads)]

    def lane(k: int) -> int:
        return sum(read(p, buffers[k]) for p in paths[k::threads])

    start = time.monotonic()
    with ThreadPoolExecutor(threads) as pool:
        size = sum(pool.map(lane, range(threads)))
    seconds = time.monotonic() - start
    return dict(
        method=method,
        files=len(paths),
        gb=size / GB,
        seconds=seconds,
        gb_per_s=size / GB / seconds,
    )


def grid(path: Path) -> NDArray[np.uint16]:
    """The BF16 bits of a file as [cells, channels]."""
    with path.open("rb") as file:
        (length,) = struct.unpack("<Q", file.read(8))
        header = json.loads(file.read(length))["features"]
    if header["dtype"] != "BF16" or header["shape"][-1] != CHANNELS:
        raise ValueError(f"{path}: expected BF16 with {CHANNELS} channels")
    bits = np.memmap(path, np.uint16, "r", offset=8 + length)
    return bits.reshape(-1, CHANNELS)


def compactness(bits: NDArray[np.uint16]) -> dict[str, float]:
    """How small a grid could get without loss, and the error of 8 bits per value."""

    def entropy(values: NDArray[Any]) -> float:
        p = np.bincount(values.ravel(), minlength=256) / values.size
        p = p[p > 0]
        return float(-(p * np.log2(p)).sum())

    x = (bits.astype(np.uint32) << 16).view(np.float32)
    low, high = x.min(0), x.max(0)
    step = np.maximum(high - low, 1e-12) / 255
    error = np.rint((x - low) / step) * step + low - x
    spread = np.maximum(x.std(0), 1e-12)
    ratio = np.sqrt((error.astype(np.float64) ** 2).mean(0)) / spread
    return dict(
        lossless_bits_of_16=entropy(bits >> 8) + entropy(bits & 255),
        int8_rms_error_over_std_median=float(np.median(ratio)),
        int8_rms_error_over_std_worst=float(ratio.max()),
    )


def busy() -> str:
    found = subprocess.run(
        ["bjobs", "-u", "all", "-r", "-noheader"], capture_output=True, text=True
    )
    if found.returncode:
        raise RuntimeError(f"bjobs: {found.stderr}")
    return found.stdout.strip()


def run(roots: Sequence[Path], total: int) -> dict[str, Any]:
    if not 0 < total <= LIMIT:
        raise ValueError(f"Read at most {LIMIT // GB} GB in all")
    share = total // (len(roots) * len(METHODS))
    results = []
    for root in roots:
        # A fixed order that is not the order of writing.
        files = sorted(
            root.glob("*/*/features.safetensors"), key=lambda p: p.parts[::-1]
        )
        rng = np.random.default_rng(4891)
        files = [files[i] for i in rng.permutation(len(files))]
        sets = choose(files, share, len(METHODS), resident)
        for method, paths in zip(METHODS, sets, strict=True):
            result = dict(root=str(root), **measure(paths, method))
            print(json.dumps(result), flush=True)
            results.append(result)
    return dict(results=results)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["run", "compactness"])
    parser.add_argument("--total-gb", type=float, default=54)
    parser.add_argument("--grid", type=Path, help="compactness: one V-JEPA file")
    args = parser.parse_args()
    if jobs := busy():
        raise SystemExit(f"Jobs are running, nothing was read:\n{jobs}")
    if args.command == "compactness":
        # Every 16th cell of one example. Reads at most 3 GB.
        print(json.dumps(compactness(np.array(grid(args.grid)[::16]))))
        return
    user = os.environ["USER"]
    roots = [
        Path("/var/tmp") / user / "mono_scene_fm_features",
        Path("/hpc_share") / user / "data/mono_scene_fm_features",
    ]
    run(roots, int(args.total_gb * GB))


if __name__ == "__main__":
    main()
