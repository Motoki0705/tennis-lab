"""Pinned V-JEPA features on disk. They belong to #4891 and are only read.

The digest of ``manifest.json`` fixes the version, the metadata and the content
of every file. Training reads parts of large files, so ``verify_split`` hashes
them once beforehand and records their file identities; ``read_pairs`` refuses
a file without such a record. ``read_verified`` hashes the bytes it returns.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

from src.tasks.ball_detection.evaluation.top_point.cases import Case
from src.tasks.ball_detection.vjepa.grid import PAIR, pair_count
from src.tennis_scene.analytics.ingest.input_files import FileRef
from src.utils.data.verification import (
    FileVersion,
    SharedFileVerification,
    file_version,
    stat_version,
)

VERIFICATION_SCHEMA = "ball_vjepa_feature_verification.v1"
SPLITS = ("train", "val")  # The final test has no features and is never opened.


@dataclass(frozen=True)
class FeaturePins:
    version: str
    manifest_sha256: str


M001_VJEPA = FeaturePins(
    "m001-vjepa21-g-v1",
    "cd6c4f3c91d10ea9c70a61c788bade00cec28a85afcc15363414c568a729eebc",
)


@dataclass(frozen=True)
class FeatureFile:
    """BF16 ``[T, H, W, D]``, one time step per pair of 30 Hz frames."""

    path: Path
    sha256: str
    shape: tuple[int, int, int, int]
    offset: int  # first tensor byte
    verified: FileVersion | None

    @property
    def pair_bytes(self) -> int:
        _, height, width, channels = self.shape
        return height * width * channels * 2

    def read_pairs(self, pairs: NDArray[np.int64]) -> Tensor:
        """Increasing time steps; consecutive ones share one read.

        ``FileRangeReader`` is not used: it advises random access, which turns
        the kernel read-ahead off and made these long reads about a third slower.
        """
        if self.verified is None:
            raise ValueError(f"{self.path}: verify the file before reading parts of it")
        if len(pairs) == 0 or pairs[0] < 0 or pairs[-1] >= self.shape[0] or np.any(np.diff(pairs) < 1):
            raise ValueError(f"{self.path}: expected increasing time steps inside the file")
        packed: NDArray[np.uint8] = np.empty(len(pairs) * self.pair_bytes, np.uint8)
        view, done = memoryview(packed), 0
        with self.path.open("rb", buffering=0) as stream:
            for run in np.split(pairs, np.flatnonzero(np.diff(pairs) > 1) + 1):
                position = self.offset + int(run[0]) * self.pair_bytes - done
                end = done + len(run) * self.pair_bytes
                while done < end:
                    count = os.preadv(stream.fileno(), [view[done:end]], position + done)
                    if count == 0:
                        raise ValueError(f"{self.path}: unexpected end of file")
                    done += count
            if self.verified != stat_version(os.fstat(stream.fileno())):
                raise ValueError(f"{self.path}: changed after its verification")
        return self._tensor(packed)

    def read_verified(self) -> Tensor:
        raw = np.fromfile(self.path, np.uint8)
        if sha256(raw).hexdigest() != self.sha256:
            raise ValueError(f"{self.path}: feature SHA-256 mismatch")
        return self._tensor(raw[self.offset:])

    def _tensor(self, raw: NDArray[np.uint8]) -> Tensor:
        return torch.from_numpy(raw).view(torch.bfloat16).reshape(-1, *self.shape[1:])


def _manifest(root: Path, pins: FeaturePins) -> dict[str, Any]:
    manifest: dict[str, Any] = FileRef(root / "manifest.json", pins.manifest_sha256).read_json()
    version = FileRef(root / "version.json", manifest["version_sha256"]).read_json()
    identity = manifest["identity"]
    if (
        identity["version"] != pins.version
        or version["identity"] != identity
        or (identity["kind"], identity["frame_stride"]) != ("video", PAIR)
    ):
        raise ValueError(f"{root}: not the {pins.version} video features of frame pairs")
    return manifest


def _tensor_offset(path: Path, shape: tuple[int, ...]) -> int:
    """Check the safetensors header against the expected tensor and file length."""
    with path.open("rb") as stream:
        length = int.from_bytes(stream.read(8), "little")
        offset, size = 8 + length, 2 * int(np.prod(shape))
        if path.stat().st_size != offset + size:
            raise ValueError(f"{path}: file length does not match features {shape}")
        header = json.loads(stream.read(length))
    header.pop("__metadata__", None)
    if header != dict(features=dict(dtype="BF16", shape=list(shape), data_offsets=[0, size])):
        raise ValueError(f"{path}: expected one BF16 tensor {shape} named features")
    return offset


def _split_rows(manifest: dict[str, Any], split: str) -> dict[tuple[str, str], dict[str, Any]]:
    if split not in SPLITS:
        raise ValueError(f"Features are opened for {SPLITS} only, not for {split!r}")
    return {
        (row["clip"], row["camera"]): row for row in manifest["examples"] if row["split"] == split
    }


def open_features(
    root: Path, cases: Sequence[Case], split: str, *, pins: FeaturePins = M001_VJEPA,
    verification: Path | None = None,
) -> tuple[FeatureFile, ...]:
    """Match each view to its features by identity, split, shape and frame numbers.

    ``verification`` is the record of ``verify_split`` that ``read_pairs`` needs.
    """
    root = root.resolve()
    manifest = _manifest(root, pins)
    identity, rows = manifest["identity"], _split_rows(manifest, split)
    records = None if verification is None else _verified_files(verification, pins)
    files = []
    for case in cases:
        key = case.key
        if key not in rows:
            raise ValueError(f"{key}: not a {split} view of {pins.version}")
        row = rows[key]
        height, width = identity["grid"]
        shape = (pair_count(len(case.frame)), height, width, identity["dim"])
        meta = FileRef.from_manifest(root, dict(path=row["meta"], sha256=row["meta_sha256"])).read_json()
        if (
            meta["identity"] != identity
            or (meta["input"]["clip"], meta["input"]["camera"], meta["input"]["split"]) != (*key, split)
            or meta["sha256"] != row["sha256"]
            or meta["dtype"] != "bf16"
        ):
            raise ValueError(f"{key}: feature metadata disagrees with the manifest")
        if meta["frame"] != case.frame.tolist():
            raise ValueError(f"{key}: features and annotation use different source frames")
        if meta["shape"] != list(shape) or row["shape"] != list(shape):
            raise ValueError(f"{key}: expected features {shape}")
        path = FileRef.from_manifest(root, dict(path=row["file"], sha256=row["sha256"])).path
        files.append(FeatureFile(
            path, row["sha256"], shape, _tensor_offset(path, shape),
            None if records is None else check_version(path, records.get(row["file"])),
        ))
    return tuple(files)


def verify_split(
    root: Path, split: str, *, pins: FeaturePins = M001_VJEPA,
    progress: Callable[[int, int], None] | None = None,
) -> dict[str, Any]:
    """Hash every feature file of a split; the result is what ``open_features`` reads."""
    root = root.resolve()
    rows = _split_rows(_manifest(root, pins), split).values()
    paths = {
        row["file"]: FileRef.from_manifest(root, dict(path=row["file"], sha256=row["sha256"]))
        for row in rows
    }
    verifier = SharedFileVerification({ref.path: ref.sha256 for ref in paths.values()})
    files = {}
    for count, (name, ref) in enumerate(paths.items(), 1):
        files[name] = stored_version(verifier.verify(ref.path))
        if progress is not None:
            progress(count, len(paths))
    return dict(schema=VERIFICATION_SCHEMA, version=pins.version,
                manifest_sha256=pins.manifest_sha256, split=split, files=files)


def stored_version(version: FileVersion) -> list[int]:
    """What a verification record keeps of a hashed file.

    The device number is left out: it changes when the data disk is attached again.
    """
    stored: list[int] = list(version[1:])
    return stored


def _verified_files(path: Path, pins: FeaturePins) -> dict[str, list[int]]:
    record = json.loads(path.read_text())
    if (record["schema"], record["manifest_sha256"]) != (VERIFICATION_SCHEMA, pins.manifest_sha256):
        raise ValueError(f"{path}: not a verification of {pins.version}")
    files: dict[str, list[int]] = record["files"]
    return files


def check_version(path: Path, stored: list[int] | None) -> FileVersion:
    """The file must still be the one that the verification record describes."""
    version = file_version(path)
    if stored is None or stored_version(version) != stored:
        raise ValueError(f"{path}: changed after its verification, or never verified")
    return version
