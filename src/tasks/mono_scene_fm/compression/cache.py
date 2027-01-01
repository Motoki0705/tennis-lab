"""The grids of finished versions once more, as the codes of one scheme.

Every file is bound to the SHA-256 of the one that it was made from, and the whole cache
to the manifests of those versions, to the scheme and to its constants. A reader that
expects anything else stops. The BF16 files are only read.
"""

from __future__ import annotations

import shutil
import threading
import time
from collections.abc import Sequence
from hashlib import sha256
from pathlib import Path

import torch
from safetensors.torch import save

from src.tennis_scene.analytics.ingest.input_files import (
    FileRef,
    file_sha256,
    json_object,
    sha256_value,
)
from src.utils.io import save_json

from ..features.inputs import Row
from ..features.store import bind_version, finish
from ..generate_dataset.dataset import publish
from ..training.disk import SharedDisk, each, inspect, load
from ..training.features import FeatureFile
from .packed import Packed
from .schemes import kept
from .store import FORMAT, tensors_sha256

FILE = "grid.safetensors"


def identity_of(scheme: str, sources: Row) -> Row:
    """``sources`` has the SHA-256 of the manifest of every version."""
    constants = tensors_sha256(kept(scheme).constants())
    return dict(
        format=FORMAT, scheme=scheme, constants_sha256=constants, sources=sources
    )


def key_of(file: FeatureFile) -> str:
    """Its version and its view."""
    return "/".join(file.path.parts[-3:-1])


def _write(
    directory: Path, file: FeatureFile, packed: Packed, meta: Row, disk: SharedDisk
) -> None:
    marks = [time.monotonic()]
    grid = torch.empty(file.elements, dtype=torch.bfloat16)
    checked = load(inspect(file, disk), grid)  # the SHA-256 of the whole BF16 file
    marks.append(time.monotonic())
    parts = kept(packed.scheme).encode(grid.view(file.shape))
    del grid
    marks.append(time.monotonic())
    data = save({k: v.contiguous() for k, v in parts.items()}, packed.metadata())
    digest = sha256(data).hexdigest()
    marks.append(time.monotonic())
    path = directory / FILE
    disk.write(path, memoryview(data))
    marks.append(time.monotonic())
    inspect(FeatureFile(path, file.shape, digest, packed), disk)
    read, encoded, hashed, written = (
        b - a for a, b in zip(marks, marks[1:], strict=False)
    )
    seconds = dict(
        read=read - checked, check=checked + hashed, encode=encoded, write=written
    )
    path = save_json(
        meta | dict(sha256=digest, bytes=len(data), seconds=seconds),
        directory / "meta.json",
    )
    (directory / "meta.sha256").write_text(file_sha256(path) + "\n")


def store(
    root: Path, scheme: str, identity: Row, file: FeatureFile, disk: SharedDisk
) -> Row:
    """Write the codes of one grid, or find the finished ones. Their row in the manifest."""
    key, packed = key_of(file), Packed(scheme, file.shape, file.sha256)
    expected = dict(
        schema_version=1,
        identity=identity,
        source_sha256=file.sha256,
        shape=list(file.shape),
    )
    if not (root / key).exists():
        with publish(root / key, shared=True) as pending:
            _write(pending, file, packed, expected, disk)
    digest = sha256_value((root / key / "meta.sha256").read_text().strip(), key)
    meta = FileRef(root / key / "meta.json", digest).read_json()
    if any(meta[k] != v for k, v in expected.items()):
        raise ValueError(f"{root / key}: codes of another grid, scheme or version")
    inspect(FeatureFile(root / key / FILE, file.shape, meta["sha256"], packed), disk)
    return dict(
        file=f"{key}/{FILE}",
        meta_sha256=digest,
        **{
            k: meta[k] for k in ("sha256", "source_sha256", "shape", "bytes", "seconds")
        },
    )


def build(
    root: Path,
    scheme: str,
    sources: Row,
    inputs_sha: str,
    files: Sequence[FeatureFile],
    disk: SharedDisk,
    workers: int,
) -> Row:
    """All ``files``. The same call goes on where an earlier one ended.

    Reads and writes share the limit of ``disk``. ``workers`` are threads, each with one
    core and a grid and its codes in RAM.
    """
    start, identity = time.monotonic(), identity_of(scheme, sources)
    bind_version(root, identity, inputs_sha)
    missing = [f for f in files if not (root / key_of(f)).exists()]
    size = sum(
        2 * Packed(scheme, f.shape, f.sha256).elements
        for f in missing  # BF16
    )
    if (free := shutil.disk_usage(root).free) < size:
        raise OSError(f"{root}: {size} bytes to write, {free} free")
    lock, done = threading.Lock(), 0

    def one(file: FeatureFile) -> Row:
        nonlocal done
        record = store(root, scheme, identity, file, disk)
        with lock:
            done += 1
            print(f"{time.strftime('%H:%M:%S')} {done}/{len(files)} {record['file']}")
        return record

    # The longest ones first, so that no thread is left with one at the end.
    order = sorted(files, key=lambda f: -f.elements)
    found = {r["file"]: r for r in each(one, order, files=workers)}
    records = [found[f"{key_of(f)}/{FILE}"] for f in files]
    written = [found[f"{key_of(f)}/{FILE}"] for f in missing]
    manifest = finish(root, identity, records, inputs_sha, len(files))
    return dict(
        identity=identity,
        manifest_sha256=manifest,
        files=len(files),
        bytes=sum(r["bytes"] for r in records),
        workers=workers,
        limit_mb_per_s=disk.mb_per_s,
        # Of this call alone. The seconds are those of all threads together.
        written=dict(
            files=len(written),
            source_bytes=sum(2 * f.elements for f in missing),
            bytes=sum(r["bytes"] for r in written),
            wall_seconds=time.monotonic() - start,
            thread_seconds={
                k: sum(r["seconds"][k] for r in written)
                for k in ("read", "check", "encode", "write")
            },
        ),
    )


class Cache:
    """A finished one, for a reader that says what it has to be."""

    def __init__(self, root: Path, scheme: str, sources: Row, inputs_sha: str):
        self.root, self.scheme = root, scheme
        found = json_object((root / "manifest.json").read_bytes(), "cache")
        expected = dict(
            schema_version=1,
            identity=identity_of(scheme, sources),
            version_sha256=file_sha256(root / "version.json"),
            input_manifest_sha256=inputs_sha,
        )
        if wrong := [k for k, v in expected.items() if found[k] != v]:
            raise ValueError(f"{root}: not {scheme} of these features, {wrong}")
        self.records = {r["file"]: r for r in found["examples"]}
        self.sha256 = file_sha256(root / "manifest.json")

    def identity(self) -> Row:
        return dict(scheme=self.scheme, manifest_sha256=self.sha256)

    def find(self, file: FeatureFile) -> FeatureFile:
        """The codes of this BF16 file."""
        name = f"{key_of(file)}/{FILE}"
        record = self.records.get(name)
        if (
            record is None
            or record["source_sha256"] != file.sha256
            or record["shape"] != list(file.shape)
        ):
            raise ValueError(f"{self.root}: no codes of {file.path}")
        packed = Packed(self.scheme, file.shape, file.sha256)
        return FeatureFile(self.root / name, file.shape, record["sha256"], packed)
