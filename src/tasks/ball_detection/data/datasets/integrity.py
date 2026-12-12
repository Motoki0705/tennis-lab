"""Dataset digests and an inventory checked without reading image shards."""

from __future__ import annotations

import hashlib
import json
import os
import stat
from collections.abc import Iterable
from pathlib import Path
from typing import Annotated, Any

from pydantic import Field

from src.tasks.ball_detection.data.datasets.contracts import Index
from src.tasks.ball_detection.data.datasets.jpeg import check_jpeg
from src.tasks.base.annotation.contracts import (
    Digest,
    Document,
    content_digest,
    relative_path,
)
from src.utils.data.verification import FileVersion, file_version, stat_version

MANIFEST = "hashes.json"
FileEntry = Annotated[tuple[str, Index, Digest], Field(strict=False)]


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key {key!r}")
        result[key] = value
    return result


def parse_json(data: bytes) -> Any:
    return json.loads(data.decode("utf-8"), object_pairs_hook=_unique_object)


def file_hash(path: Path, *, jpeg_lengths: Iterable[int] | None = None) -> FileEntry:
    with path.open("rb") as stream:
        version = stat_version(os.fstat(stream.fileno()))
        if jpeg_lengths is None:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        else:
            hasher = hashlib.sha256()
            for index, length in enumerate(jpeg_lengths):
                payload = stream.read(length)
                try:
                    if len(payload) != length:
                        raise ValueError("Short JPEG byte range")
                    check_jpeg(payload)
                except ValueError as error:
                    raise ValueError(f"{path} frame {index}: {error}") from error
                hasher.update(payload)
            if stream.tell() != version[2]:
                raise ValueError(f"{path}: JPEG ranges do not cover the shard")
            digest = hasher.hexdigest()
        if version != stat_version(
            os.fstat(stream.fileno())
        ) or version != file_version(path):
            raise ValueError(f"{path}: file changed during hashing")
    return path.name, version[2], digest


class HashManifest(Document):
    files: tuple[FileEntry, ...] = Field(strict=False)
    digest: Digest

    def check(self) -> None:
        paths = [relative_path(entry[0]) for entry in self.files]
        if not paths or paths != sorted(set(paths)) or MANIFEST in paths:
            raise ValueError(
                "Expected unique sorted dataset paths excluding hashes.json"
            )
        if self.digest != content_digest(self.files):
            raise ValueError("Dataset digest differs from its hash list")


def _inventory(root: Path) -> dict[str, FileVersion]:
    files: dict[str, FileVersion] = {}
    if not root.is_dir():
        raise ValueError(f"Dataset directory is missing: {root}")

    def fail(error: OSError) -> None:
        raise error

    for folder, dirs, names in os.walk(root, onerror=fail):
        directory = Path(folder)
        for name in dirs:
            if (directory / name).is_symlink():
                raise ValueError(f"Dataset directory is a symlink: {directory / name}")
        for name in names:
            path = directory / name
            status = path.lstat()
            if not stat.S_ISREG(status.st_mode):
                raise ValueError(f"Dataset file is not regular: {path}")
            files[path.relative_to(root).as_posix()] = stat_version(status)
    return files


class Inventory:
    def __init__(self, root: Path, expected_digest: str | None = None) -> None:
        self.root = root.resolve()
        self.versions = _inventory(self.root)
        if MANIFEST not in self.versions:
            raise ValueError(f"{root}: missing {MANIFEST}")
        self.manifest = HashManifest.model_validate(
            parse_json((self.root / MANIFEST).read_bytes())
        )
        self.manifest.check()
        if file_version(self.root / MANIFEST) != self.versions[MANIFEST]:
            raise ValueError(f"{root}: hash list changed during opening")
        if expected_digest is not None and expected_digest != self.manifest.digest:
            raise ValueError(f"{root}: dataset digest differs from the expected digest")
        self.entries = {
            name: (size, digest) for name, size, digest in self.manifest.files
        }
        actual = self.versions.keys() - {MANIFEST}
        if actual != self.entries.keys():
            raise ValueError(
                f"{root}: file set mismatch (missing={sorted(self.entries.keys() - actual)}, "
                f"extra={sorted(actual - self.entries.keys())})"
            )
        for name, (size, _) in self.entries.items():
            if size != self.versions[name][2]:
                raise ValueError(f"{root / name}: file length differs from hash list")

    def path(self, name: str) -> Path:
        if name not in self.entries:
            raise ValueError(f"{name}: file absent from dataset hash list")
        return self.root / name

    def read(self, name: str) -> bytes:
        path = self.path(name)
        data = path.read_bytes()
        size, digest = self.entries[name]
        if (len(data), hashlib.sha256(data).hexdigest()) != (
            size,
            digest,
        ) or file_version(path) != self.versions[name]:
            raise ValueError(
                f"{path}: file SHA-256 or identity differs from the hash list"
            )
        return data

    def verify_file(
        self, name: str, *, jpeg_lengths: Iterable[int] | None = None
    ) -> None:
        path = self.path(name)
        _, size, digest = file_hash(path, jpeg_lengths=jpeg_lengths)
        if (size, digest) != self.entries[name] or file_version(path) != self.versions[
            name
        ]:
            raise ValueError(
                f"{path}: file SHA-256 or identity differs from the hash list"
            )
