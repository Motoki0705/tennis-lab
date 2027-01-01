"""Validate every feature stream against the same immutable single-view rows."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from math import prod
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from torch import Tensor

from src.tennis_scene.analytics.ingest.input_files import (
    FileRef,
    file_sha256,
    json_object,
    sha256_value,
)

from ..compression.packed import Packed
from ..configuration.flow import FeatureSpec
from ..features.inputs import MODEL, REVISION, Inputs, Row
from ..features.runtime import MODEL_SHA
from ..features.store import check_example, example_key, metadata
from ..generate_dataset.inputs import Arrays
from .disk import SharedDisk, digest


def file_identity(path: Path) -> tuple[int, int, int, int]:
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


def elements(shape: tuple[int, ...], packed: Packed | None) -> int:
    """BF16 numbers that the grid is, or that take the room of its codes."""
    return prod(shape) if packed is None else packed.elements


@dataclass(frozen=True)
class GridFile:
    """A verified mmap descriptor, never a huge pickled CPU tensor."""

    path: Path
    shape: tuple[int, ...]
    stamp: tuple[int, int, int, int]
    # If the file has codes: ``shape`` is that of the grid.
    packed: Packed | None = None

    @property
    def elements(self) -> int:
        return elements(self.shape, self.packed)

    def open(self) -> Tensor:
        grid = load_file(self.path, device="cpu", backend="mmap")["features"]
        if (
            grid.shape != self.shape
            or grid.dtype != torch.bfloat16
            or file_identity(self.path) != self.stamp
        ):
            raise ValueError(f"Feature tensor changed after verification: {self.path}")
        return grid


@dataclass(frozen=True)
class FeatureFile:
    """A grid whose place is known. Nobody has checked its bytes yet."""

    path: Path
    shape: tuple[int, ...]
    sha256: str
    packed: Packed | None = None  # as in ``GridFile``

    @property
    def elements(self) -> int:
        return elements(self.shape, self.packed)


class Stream:
    def __init__(
        self,
        source: Inputs,
        root: Path,
        spec: FeatureSpec | None,
        smoke: bool,
    ):
        self.inputs_sha = source.manifest_sha
        self.root = root
        self.smoke = smoke
        self.disk = SharedDisk()  # for ``verify``, one file after the other
        path = root / "version.json"
        version = json_object(path.read_bytes(), "features")
        identity = self.identity = version["identity"]
        expected = spec or FeatureSpec(
            version=root.name, backbone=MODEL, revision=REVISION, kind="lm", dim=2048
        )
        if (
            version["schema_version"] != 1
            or version["input_manifest_sha256"] != self.inputs_sha
            or identity["version"] != root.name
            or root.name != expected.version
            or (
                expected.revision is not None
                and identity["revision"] != expected.revision
            )
            or not identity["revision"]
            or identity["model"] != expected.backbone
            or identity["frozen"]["trainable"] != 0
            or identity["frozen"]["training_modules"] != 0
        ):
            raise ValueError(f"{root}: incompatible feature version, backbone or input")
        digest = sha256_value(identity["model_files_sha256"], expected.backbone)
        if expected.backbone == MODEL and digest != MODEL_SHA:
            raise ValueError("Qwen4 snapshot SHA-256 mismatch")
        if (
            expected.backbone == "dinov3_vitl16"
            and digest
            != "8aa4cbddda325040fc78db2c272754af6ebe8ff2c55f6ec4f1964d8890f66035"
        ):
            raise ValueError("DINOv3 snapshot SHA-256 mismatch")
        layout = {"grid", "frame_stride", "dim", "kind"}
        if expected.kind == "lm" and not layout.intersection(identity):
            # Only the original Qwen format predates the explicit layout.
            self.spec = expected
        else:
            if not layout.issubset(identity):
                raise ValueError(
                    "Missing grid, frame_stride, dim or kind in feature manifest"
                )
            self.spec = FeatureSpec(
                version=root.name,
                backbone=identity["model"],
                revision=identity["revision"],
                kind=identity["kind"],
                dim=identity["dim"],
                grid=tuple(identity["grid"]),
                frame_stride=identity["frame_stride"],
            )
            if (
                self.spec.grid != expected.grid
                or self.spec.frame_stride != expected.frame_stride
                or self.spec.kind != expected.kind
                or self.spec.dim is None
                or (expected.dim is not None and self.spec.dim != expected.dim)
            ):
                raise ValueError("Feature grid, stride, kind or dimensions disagree")
        self.version_sha = file_sha256(path)
        self.manifest_sha = None
        self.checked: dict[str, str] = {}
        self.records: dict[str, Row] = {}
        if not smoke:
            path = root / "manifest.json"
            doc = json_object(path.read_bytes(), "features manifest")
            if (
                doc["schema_version"] != 1
                or doc["input_manifest_sha256"] != self.inputs_sha
                or doc["identity"] != identity
                or doc["version_sha256"] != self.version_sha
                or [example_key(r) for r in doc["examples"]]
                != [example_key(r) for r in source.rows]
                or any(
                    record["shape"] != self.spec.shape(row["frames"])
                    for row, record in zip(source.rows, doc["examples"], strict=True)
                )
            ):
                raise ValueError(
                    f"{root}: feature manifest disagrees with input, version or dimensions"
                )
            self.manifest_sha = file_sha256(path)
            self.records = {example_key(r): r for r in doc["examples"]}

    def _expected(self, row: Row, table: Arrays) -> Row:
        expected: Row = metadata(row, table, self.identity, self.inputs_sha)
        expected["shape"] = self.spec.shape(row["frames"])
        stride = self.spec.frame_stride
        k = np.arange(row["frames"])
        if ("seconds" in table and not np.array_equal(k / 30, table["seconds"])) or (
            "k" in table and not np.array_equal(k, table["k"])
        ):
            raise ValueError("Expected the original 30 Hz output timeline")
        start = k[::stride]
        centers = (start + np.minimum(start + stride - 1, row["frames"] - 1)) / 60
        if stride == 2 and not np.array_equal(table["patch_center_s"], centers):
            raise ValueError("Feature centers disagree with the output timeline")
        expected["patch_center_s"] = centers.tolist()
        return expected

    def find(self, row: Row, table: Arrays) -> FeatureFile:
        """Everything about the grid of an encoder but its bytes.

        Encoder records have no text token IDs. Check the shared store fields and
        hashes independently of tokenizer-specific diagnostics.
        """
        if self.spec.kind == "lm":
            raise ValueError("The tokens of an LM are checked together with its grid")
        key = example_key(row)
        expected = self._expected(row, table)
        directory = self.root / key
        sha = sha256_value((directory / "meta.sha256").read_text().strip(), key)
        meta = FileRef(directory / "meta.json", sha).read_json()
        if any(meta.get(k) != v for k, v in expected.items()):
            raise ValueError(f"{key}: incompatible encoder metadata")
        path = directory / "features.safetensors"
        record = dict(
            clip=row["clip"],
            camera=row["camera"],
            split=row["split"],
            file=f"{key}/{path.name}",
            meta=f"{key}/meta.json",
            meta_sha256=sha,
            shape=expected["shape"],
            sha256=meta["sha256"],
        )
        if not self.smoke and any(
            self.records[key].get(k) != v for k, v in record.items()
        ):
            raise ValueError(f"{key}: encoder record mismatch")
        self.checked[key] = sha
        return FeatureFile(path, tuple(expected["shape"]), meta["sha256"])

    def verify(self, row: Row, table: Arrays) -> GridFile:
        """Read the whole grid, within the limit of the shared disk. What maps it later
        finds it in the page cache, as long as it stays there."""
        key = example_key(row)
        stamp = file_identity(self.root / key / "features.safetensors")
        if self.spec.kind != "lm":
            found = self.find(row, table)
            if digest(found.path, self.disk) != found.sha256:
                raise ValueError(f"{found.path}: SHA-256 mismatch")
            return GridFile(found.path, found.shape, stamp)
        expected = self._expected(row, table)
        record = check_example(self.root, expected, partial(digest, disk=self.disk))
        if not self.smoke and self.records[key] != record:
            raise ValueError(f"{key}: feature record mismatch")
        self.checked[key] = record["meta_sha256"]
        return GridFile(self.root / record["file"], tuple(expected["shape"]), stamp)

    def provenance(self) -> Row:
        return dict(
            features=self.identity["version"],
            revision=self.identity["revision"],
            version_sha256=self.version_sha,
            feature_manifest_sha256=self.manifest_sha,
            feature_metadata_sha256=self.checked,
        )
