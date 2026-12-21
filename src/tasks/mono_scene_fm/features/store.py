"""One atomically published directory per example and one final manifest."""

from __future__ import annotations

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


def metadata(row: Row, table: Arrays, identity: Row) -> Row:
    t = (row["frames"] + 1) // 2
    return dict(
        schema_version=1,
        identity=identity,
        input_manifest_sha256=INPUT_SHA,
        input=row,
        shape=[t, 14, 24, 2048],
        dtype="bf16",
        frame=table["frame"].tolist(),
        pts=table["pts"].tolist(),
        patch_center_s=table["patch_center_s"].tolist(),
    )


def save_example(root: Path, features: Tensor, meta: Row) -> None:
    if (
        list(features.shape) != meta["shape"]
        or features.dtype != torch.bfloat16
        or not torch.isfinite(features).all()
    ):
        raise ValueError("Expected finite BF16 [T,14,24,2048]")
    with publish(root / example_key(meta["input"])) as directory:
        path = directory / "features.safetensors"
        save_file({"features": features.contiguous()}, path)
        meta_path = save_json(
            {**meta, "sha256": file_sha256(path)}, directory / "meta.json"
        )
        (directory / "meta.sha256").write_text(file_sha256(meta_path) + "\n")


def check_example(root: Path, expected: Row) -> Row:
    row = expected["input"]
    key = example_key(row)
    directory = root / key
    meta_sha = sha256_value((directory / "meta.sha256").read_text().strip(), key)
    meta = FileRef(directory / "meta.json", meta_sha).read_json()
    t = expected["shape"][0]
    if (
        any(meta[k] != v for k, v in expected.items())
        or meta["video_grid_thw"] != [[t, 28, 48]]
        or meta["video_tokens"] != t * 336
        or meta["tokens"] <= meta["video_tokens"]
    ):
        raise ValueError(f"{key}: incompatible feature metadata")
    sha256_value(meta["input_ids_sha256"], key)
    path = FileRef(directory / "features.safetensors", meta["sha256"]).verify()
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
        **{
            k: meta[k]
            for k in (
                "shape",
                "tokens",
                "video_tokens",
                "seconds",
                "peak_allocated",
                "peak_reserved",
            )
        },
    )


def _bind(path: Path, expected: Row) -> str:
    if not path.exists():
        with publish(path, file=True) as pending:
            save_json(expected, pending)
    digest: str = file_sha256(path)
    if FileRef(path, digest).read_json() != expected:
        raise ValueError(f"Incompatible feature version: {path}")
    return digest


def bind_version(root: Path, identity: Row) -> str:
    # Fail before producing any examples if a prior attempt used another
    # revision, chunk size, environment or input manifest.
    return _bind(
        root / "version.json",
        dict(schema_version=1, identity=identity, input_manifest_sha256=INPUT_SHA),
    )


def finish(root: Path, identity: Row, records: list[Row]) -> str:
    if len(records) != 220 or len({r["file"] for r in records}) != 220:
        raise ValueError("Refusing to finalize incomplete features")
    manifest = dict(
        schema_version=1,
        identity=identity,
        version_sha256=bind_version(root, identity),
        input_manifest_sha256=INPUT_SHA,
        examples=records,
    )
    path = root / "manifest.json"
    return _bind(path, manifest)
