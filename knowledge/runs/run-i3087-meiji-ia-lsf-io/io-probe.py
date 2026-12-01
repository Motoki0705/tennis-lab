#!/usr/bin/env python3
import os
import random
import subprocess
import sys
import time
from pathlib import Path

SMALL_COUNT = 3000
SMALL_SIZE = 100 * 1024
LARGE_SIZE = 2 * 1024**3
BLOCK = 8 * 1024**2

def files(root, shape):
    if shape == "small":
        paths = [root / "small" / ("{:05}.bin".format(i)) for i in range(SMALL_COUNT)]
        random.Random(3087).shuffle(paths)
        return paths, SMALL_SIZE
    if shape == "large":
        return [root / "large.bin"], LARGE_SIZE
    raise ValueError(shape)

def prepare(paths, size):
    paths[0].parent.mkdir(parents=True, exist_ok=True)
    for path in paths:
        with path.open("xb") as stream:
            remaining = size
            while remaining:
                count = min(remaining, BLOCK)
                stream.write(os.urandom(count))
                remaining -= count
            stream.flush()
            os.fsync(stream.fileno())

def evict_and_measure_residency(paths):
    for path in paths:
        with path.open("rb") as stream:
            os.posix_fadvise(stream.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    resident = []
    for start in range(0, len(paths), 256):
        batch = paths[start:start + 256]
        output = subprocess.check_output([
            "fincore", "--bytes", "--noheadings", "--output", "RES",
        ] + [str(path) for path in batch])
        counts = [int(value) for value in output.split()]
        if len(counts) != len(batch):
            raise RuntimeError("fincore did not report all files")
        resident.extend(counts)
    return sum(resident)

def read(paths, size):
    cache_bytes = evict_and_measure_residency(paths)
    start = time.monotonic()
    for path in paths:
        with path.open("rb") as stream:
            count = sum(len(block) for block in iter(lambda: stream.read(BLOCK), b""))
            if count != size:
                raise RuntimeError("short read: {} expected {}".format(count, size))
    elapsed = time.monotonic() - start
    return cache_bytes, elapsed

action, path, shape, label = sys.argv[1:]
paths, size = files(Path(path), shape)
byte_count = len(paths) * size
if action == "prepare":
    start = time.monotonic()
    prepare(paths, size)
    print("prepare {} {} files={} bytes={} seconds={:.3f}".format(
        label, shape, len(paths), byte_count, time.monotonic() - start), flush=True)
elif action == "read":
    cache_bytes, elapsed = read(paths, size)
    print("{} {} files={} bytes={} resident_bytes={} seconds={:.3f} MB/s={:.2f}".format(
        label, shape, len(paths), byte_count, cache_bytes, elapsed,
        byte_count / elapsed / 1e6), flush=True)
else:
    raise ValueError(action)
