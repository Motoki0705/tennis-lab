"""One atomically published directory per example and one final manifest.

The versions are on NFS, so everything is published as ``shared``.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import Tensor

from src.tennis_scene.analytics.ingest.input_files import (
    FileRef,
    file_sha256,
    sha256_value,
)
from src.utils.io import save_json

from ..generate_dataset.dataset import publish
from ..generate_dataset.inputs import Arrays
from .inputs import INPUT_SHA, Row


def example_key(row: Row) -> str:
    return f"{row['clip']}-{row['camera']}"


def metadata(
    row: Row, table: Arrays, identity: Row, inputs_sha: str = INPUT_SHA
) -> Row:
    # Preserve the original Qwen4 metadata byte-for-byte.
    layout = {"grid", "frame_stride", "dim", "kind"}
    n = row["frames"]
    if layout.intersection(identity):
        if not layout.issubset(identity) or identity["frame_stride"] not in (1, 2):
            raise ValueError("Invalid feature layout")
        stride = identity["frame_stride"]
        shape = [(n + stride - 1) // stride, *identity["grid"], identity["dim"]]
        centers = [(i + min(i + stride - 1, n - 1)) / 60 for i in range(0, n, stride)]
    else:
        shape = [(n + 1) // 2, 14, 24, 2048]
        centers = table["patch_center_s"].tolist()
    return dict(
        schema_version=1,
        identity=identity,
        input_manifest_sha256=inputs_sha,
        input=row,
        shape=shape,
        dtype="bf16",
        frame=table["frame"].tolist(),
        pts=table["pts"].tolist(),
        patch_center_s=centers,
    )


def save_example(root: Path, features: Tensor, meta: Row) -> None:
    if (
        list(features.shape) != meta["shape"]
        or features.dtype != torch.bfloat16
        or not all(torch.isfinite(x).all() for x in features.split(8))
    ):
        raise ValueError("Expected finite BF16 [T,H,W,D]")
    with publish(root / example_key(meta["input"]), shared=True) as directory:
        path = directory / "features.safetensors"
        save_file({"features": features.contiguous()}, path)
        meta_path = save_json(
            {**meta, "sha256": file_sha256(path)}, directory / "meta.json"
        )
        (directory / "meta.sha256").write_text(file_sha256(meta_path) + "\n")


def check_example(
    root: Path, expected: Row, digest: Callable[[Path], str] = file_sha256
) -> Row:
    """``digest`` reads the whole grid."""
    row = expected["input"]
    key = example_key(row)
    directory = root / key
    meta_sha = sha256_value((directory / "meta.sha256").read_text().strip(), key)
    meta = FileRef(directory / "meta.json", meta_sha).read_json()
    t = expected["shape"][0]
    if any(meta[k] != v for k, v in expected.items()):
        raise ValueError(f"{key}: incompatible feature metadata")
    fields = ["shape", "seconds", "peak_allocated", "peak_reserved"]
    if expected["identity"].get("kind", "lm") == "lm":
        if (
            meta["video_grid_thw"] != [[t, 28, 48]]
            or meta["video_tokens"] != t * 336
            or meta["tokens"] <= meta["video_tokens"]
        ):
            raise ValueError(f"{key}: incompatible feature metadata")
        sha256_value(meta["input_ids_sha256"], key)
        fields[1:1] = ["tokens", "video_tokens"]
    else:
        if meta["video_tokens"] != t * expected["shape"][1] * expected["shape"][2]:
            raise ValueError(f"{key}: incompatible encoder token count")
        fields.append("video_tokens")
    path = directory / "features.safetensors"
    if digest(path) != sha256_value(meta["sha256"], key):
        raise ValueError(f"{path}: SHA-256 mismatch")
    with safe_open(path, framework="pt", device="cpu") as reader:
        tensor = reader.get_tensor("features")
        if list(tensor.shape) != expected["shape"] or tensor.dtype != torch.bfloat16:
            raise ValueError(f"{key}: tensor format mismatch")
    return dict(
        clip=row["clip"],
        camera=row["camera"],
        split=row["split"],
        file=f"{key}/{path.name}",
        sha256=meta["sha256"],
        meta=f"{key}/meta.json",
        meta_sha256=meta_sha,
        **{k: meta[k] for k in fields},
    )


def _bind(path: Path, expected: Row) -> str:
    if not path.exists():
        with publish(path, file=True, shared=True) as pending:
            save_json(expected, pending)
    digest: str = file_sha256(path)
    if FileRef(path, digest).read_json() != expected:
        raise ValueError(f"Incompatible feature version: {path}")
    return digest


def bind_version(root: Path, identity: Row, inputs_sha: str = INPUT_SHA) -> str:
    # Fail before producing any examples if a prior attempt used another
    # revision, chunk size, environment or input manifest.
    return _bind(
        root / "version.json",
        dict(schema_version=1, identity=identity, input_manifest_sha256=inputs_sha),
    )


def finish(
    root: Path,
    identity: Row,
    records: list[Row],
    inputs_sha: str = INPUT_SHA,
    count: int = 220,
) -> str:
    if len(records) != count or len({r["file"] for r in records}) != count:
        raise ValueError("Refusing to finalize incomplete features")
    manifest = dict(
        schema_version=1,
        identity=identity,
        version_sha256=bind_version(root, identity, inputs_sha),
        input_manifest_sha256=inputs_sha,
        examples=records,
    )
    path = root / "manifest.json"
    return _bind(path, manifest)
