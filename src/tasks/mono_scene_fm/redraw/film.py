"""The frames of every view, small and lossless: decoded once, and read many times.

A video takes 25 ms of a core for each frame that is used, because it is larger, twice as
fast and packed for its size. Here a frame takes 1 ms. What comes back are the bytes that
``decode_video`` gives.

A file is one zstd frame after the other, each of them for one frame of the video: green,
and red and blue less green, all less the frame before it, modulo 256. The sums that undo
this are left to the device that wants the frames.
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import time
from collections.abc import Generator, Iterable, Iterator, Sequence
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from typing import Protocol

import av
import cv2
import numpy as np
import pyarrow as pa  # type: ignore[import-untyped]
import torch
from numpy.typing import NDArray
from torch import Tensor

from src.tennis_scene.analytics.ingest.input_files import (
    FileRef,
    file_sha256,
    json_object,
    sha256_value,
)
from src.utils.io import save_json

from ..allmatch.inputs import AllMatchInputs
from ..features.inputs import Inputs, Row
from ..features.paths import shared_feature_directory
from ..features.store import bind_version, example_key, finish
from ..generate_dataset.dataset import publish
from ..generate_dataset.inputs import IMAGE_SIZE, Arrays
from ..training.disk import CHUNK, SharedDisk
from .flip import flip_frames

VERSION = "allmatch-frames-768-v1"
LEVEL = 9  # of zstd. Higher ones are slower to write and hardly smaller.
WIDTH, HEIGHT = IMAGE_SIZE
SIZE = 3 * HEIGHT * WIDTH
FILE = "frames.zst"
PART = 64  # frames on their way to the GPU


def _codec() -> pa.Codec:
    return pa.Codec("zstd", compression_level=LEVEL)


def _planes(frame: NDArray[np.uint8]) -> NDArray[np.uint8]:
    planes = np.ascontiguousarray(frame.transpose(2, 0, 1))
    if np.shares_memory(planes, frame):
        planes = planes.copy()
    planes[0] -= planes[1]
    planes[2] -= planes[1]
    return planes


def pack(rgb: NDArray[np.uint8]) -> tuple[bytes, list[int]]:
    """The file of [T,448,768,3], and the bytes that every frame has in it."""
    if rgb.shape[1:] != (HEIGHT, WIDTH, 3) or rgb.dtype != np.uint8 or not len(rgb):
        raise ValueError("Expected uint8 frames [T,448,768,3]")
    codec, before = _codec(), np.zeros((3, HEIGHT, WIDTH), np.uint8)
    parts = []
    for frame in rgb:
        planes = _planes(frame)
        parts.append(codec.compress(planes - before, asbytes=True))
        before = planes
    return b"".join(parts), [len(p) for p in parts]


def _differences(data: memoryview, sizes: Sequence[int]) -> Iterator[NDArray[np.uint8]]:
    if sum(sizes) != len(data):
        raise ValueError("The file and the sizes of its frames disagree")
    codec, start = _codec(), 0
    for size in sizes:
        frame = codec.decompress(data[start : start + size], SIZE)
        yield np.frombuffer(frame, np.uint8).reshape(3, HEIGHT, WIDTH)
        start += size


def unpack(data: memoryview, sizes: Sequence[int], out: NDArray[np.uint8]) -> None:
    """The differences into ``out`` [T,3,448,768], for ``restore``."""
    for frame, found in zip(out, _differences(data, sizes), strict=True):
        frame[:] = found


def rgb_of(data: memoryview, sizes: Sequence[int]) -> NDArray[np.uint8]:
    """[T,448,768,3] on the CPU, where this is much faster than ``restore``."""
    out: NDArray[np.uint8] = np.empty((len(sizes), HEIGHT, WIDTH, 3), np.uint8)
    planes = np.zeros((3, HEIGHT, WIDTH), np.uint8)
    for frame, found in zip(out, _differences(data, sizes), strict=True):
        planes += found
        green = planes[1]
        cv2.merge((planes[0] + green, green, planes[2] + green), frame)
    return out


def restore(differences: Tensor, out: Tensor, *, mirrored: bool = False) -> None:
    """Into ``out`` [T,448,768,3] on its device, a part at a time."""
    before = out.new_zeros(3, HEIGHT, WIDTH)
    for start in range(0, len(out), PART):
        moved = differences[start : start + PART].to(out.device)
        planes = torch.cumsum(moved, 0, dtype=torch.uint8) + before
        before = planes[-1].clone()
        planes[:, 0] += planes[:, 1]
        planes[:, 2] += planes[:, 1]
        rgb = planes.movedim(1, -1)
        out[start : start + PART] = flip_frames(rgb) if mirrored else rgb


def _identity() -> Row:
    return dict(
        version=VERSION,
        codec="zstd",
        level=LEVEL,
        layout="G, R-G, B-G in the order RGB, less the frame before, modulo 256",
        size=list(IMAGE_SIZE),
        av=av.__version__,
        cv2=cv2.__version__,
    )


def _expected(source: Inputs, row: Row, table: Arrays) -> Row:
    return dict(
        schema_version=1,
        identity=_identity(),
        input_manifest_sha256=source.manifest_sha,
        input=row,
        frame=table["frame"].tolist(),
        pts=table["pts"].tolist(),
    )


def store(source: Inputs, root: Path, row: Row) -> Row:
    """Write one view, or check the finished one. Returns its row in the manifest."""
    key = example_key(row)
    expected = _expected(source, row, source.read(row))
    if not (root / key).exists():
        start = time.monotonic()
        rgb = source.decode(row, source.read(row))
        decoded = time.monotonic()
        data, sizes = pack(rgb)
        if not np.array_equal(rgb_of(memoryview(data), sizes), rgb):
            raise ValueError(f"{key}: the frames do not come back")
        with publish(root / key, shared=True) as pending:
            (pending / FILE).write_bytes(data)
            meta = save_json(
                dict(
                    **expected,
                    sizes=sizes,
                    sha256=sha256(data).hexdigest(),
                    rgb_sha256=sha256(rgb).hexdigest(),
                    decode_seconds=decoded - start,
                    pack_seconds=time.monotonic() - decoded,
                ),
                pending / "meta.json",
            )
            (pending / "meta.sha256").write_text(file_sha256(meta) + "\n")
    digest = sha256_value((root / key / "meta.sha256").read_text().strip(), key)
    found = FileRef(root / key / "meta.json", digest).read_json()
    if any(found[k] != v for k, v in expected.items()):
        raise ValueError(f"{key}: frames of another input or version")
    path = FileRef(root / key / FILE, found["sha256"]).verify()
    if path.stat().st_size != sum(found["sizes"]):
        raise ValueError(f"{key}: the file and the sizes of its frames disagree")
    return dict(
        clip=row["clip"],
        camera=row["camera"],
        split=row["split"],
        file=f"{key}/{FILE}",
        meta_sha256=digest,
        **{k: found[k] for k in ("sizes", "sha256", "rgb_sha256")},
    )


def build(source: Inputs, root: Path, processes: int) -> Row:
    """All views. The same call goes on where an earlier one ended."""
    identity = _identity()
    bind_version(root, identity, source.manifest_sha, shared=True)
    records = []
    with ProcessPoolExecutor(processes, mp.get_context("spawn")) as pool:
        try:
            # The longest ones first, so that no process is left with one at the end.
            jobs = {
                example_key(row): pool.submit(store, source, root, row)
                for row in sorted(source.rows, key=lambda r: -r["frames"])
            }
            for row in source.rows:
                records.append(jobs[example_key(row)].result())
                print(
                    f"{len(records)}/{len(source.rows)} {example_key(row)}", flush=True
                )
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)
            raise
    digest = finish(
        root, identity, records, source.manifest_sha, len(source.rows), shared=True
    )
    return dict(
        views=len(records),
        frames=sum(len(r["sizes"]) for r in records),
        bytes=sum(sum(r["sizes"]) for r in records),
        manifest_sha256=digest,
    )


class Frames:
    """A finished version. It reads like the inputs whose videos it was made from."""

    def __init__(self, source: Inputs, root: Path):
        self.source, self.root = source, root
        self.rows, self.manifest_sha = source.rows, source.manifest_sha
        found = json_object((root / "manifest.json").read_bytes(), "frames")
        records = {example_key(r): r for r in found["examples"]}
        if (
            found["schema_version"] != 1
            or found["identity"]["version"] != VERSION
            or found["input_manifest_sha256"] != source.manifest_sha
            or found["version_sha256"] != file_sha256(root / "version.json")
            or any(
                len(records[example_key(r)]["sizes"]) != r["frames"] for r in self.rows
            )
        ):
            raise ValueError(f"{root}: not the frames of these inputs")
        self.records = records
        self.sha256 = file_sha256(root / "manifest.json")

    def identity(self) -> Row:
        return dict(version=VERSION, manifest_sha256=self.sha256)

    def record(self, row: Row) -> Row:
        found: Row = self.records[example_key(row)]
        return found

    def read(self, row: Row) -> Arrays:
        return self.source.read(row)

    def decode(self, row: Row, table: Arrays) -> NDArray[np.uint8]:
        """On the CPU, for the extraction of features. Checks the pixels themselves."""
        record = self.record(row)
        data = (self.root / record["file"]).read_bytes()
        if sha256(data).hexdigest() != record["sha256"]:
            raise ValueError(f"{record['file']}: SHA-256 mismatch")
        rgb = rgb_of(memoryview(data), record["sizes"])
        if sha256(rgb).hexdigest() != record["rgb_sha256"]:
            raise ValueError(f"{record['file']}: other pixels than were stored")
        return rgb


class Wanted(Protocol):
    @property
    def view(self) -> int: ...

    @property
    def mirrored(self) -> bool: ...


class Film:
    """Hands out the frames of ``rows[step.view]`` for every step, in their order.

    One thread reads and unpacks the next two views while the caller computes. All reads
    go through ``disk``, with its limit and its watch, and before those of the grids: of
    these, more are ready. In RAM are two buffers as large as the longest view and one
    compressed file: ``ram_bytes``.
    """

    def __init__(
        self,
        frames: Frames,
        rows: Sequence[Row],
        disk: SharedDisk,
        device: torch.device,
    ):
        self.frames, self.rows, self.disk, self.device = frames, rows, disk, device
        records = [frames.record(row) for row in rows]
        for record in records:  # a missing or a cut file stops the run at its start
            path = frames.root / record["file"]
            if path.stat().st_size != sum(record["sizes"]):
                raise ValueError(f"{path}: not the size that was stored")
        longest = max(len(r["sizes"]) for r in records)
        shape = (longest, 3, HEIGHT, WIDTH)
        cuda = device.type == "cuda"
        self.slots = [
            torch.empty(shape, dtype=torch.uint8, pin_memory=cuda) for _ in range(2)
        ]
        self.out = torch.empty(
            (longest, HEIGHT, WIDTH, 3), dtype=torch.uint8, device=device
        )
        self.ram_bytes = sum(s.nbytes for s in self.slots) + max(
            sum(r["sizes"]) for r in records
        )
        self.totals = dict(
            films=0, bytes=0, read_seconds=0.0, hash_seconds=0.0, unpack_seconds=0.0
        )

    def _load(self, record: Row, slot: Tensor, readers: ThreadPoolExecutor) -> None:
        path, size = self.frames.root / record["file"], sum(record["sizes"])
        start = time.monotonic()
        data = memoryview(bytearray(size))
        parts = [
            readers.submit(self.disk.fill, path, data[i : i + CHUNK], i, urgent=True)
            for i in range(0, size, CHUNK)
        ]
        for part in parts:
            part.result()
        read = time.monotonic()
        if sha256(data).hexdigest() != record["sha256"]:
            raise ValueError(f"{path}: SHA-256 mismatch")
        hashed = time.monotonic()
        unpack(data, record["sizes"], slot[: len(record["sizes"])].numpy())
        for key, value in dict(
            films=1,
            bytes=size,
            read_seconds=read - start,
            hash_seconds=hashed - read,
            unpack_seconds=time.monotonic() - hashed,
        ).items():
            self.totals[key] += value

    def __call__(self, steps: Iterable[Wanted]) -> Generator[Tensor]:
        """uint8 [T,448,768,3] on the device. The next one is written over it."""
        readers = ThreadPoolExecutor(self.disk.readers, thread_name_prefix="fm-film")
        unpacker = ThreadPoolExecutor(1, thread_name_prefix="fm-unpack")
        order: Iterator[Wanted] = iter(steps)
        queue: list[tuple[Wanted, Tensor, Future[None]]] = []

        def begin(slot: Tensor) -> None:
            if (step := next(order, None)) is not None:
                record = self.frames.record(self.rows[step.view])
                job = unpacker.submit(self._load, record, slot, readers)
                queue.append((step, slot, job))

        try:
            for slot in self.slots:
                begin(slot)
            while queue:
                step, slot, job = queue.pop(0)
                job.result()
                out = self.out[: self.rows[step.view]["frames"]]
                restore(slot[: len(out)], out, mirrored=step.mirrored)
                begin(slot)
                yield out
        finally:
            # The unpacker waits for its readers, so they come to an end first.
            readers.shutdown(cancel_futures=True)
            unpacker.shutdown(cancel_futures=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allmatch", type=Path, required=True)
    parser.add_argument("--processes", type=int, required=True)
    args = parser.parse_args()
    source = AllMatchInputs(args.allmatch / "inputs", args.allmatch / "videos")
    print(build(source, shared_feature_directory(VERSION), args.processes))


if __name__ == "__main__":
    main()
