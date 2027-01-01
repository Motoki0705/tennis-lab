"""One file with the parts of a scheme, and what they are. Nothing stands in for it: a
file that is damaged, or of another scheme, format or shape, stops the reader."""

from __future__ import annotations

import json
from collections.abc import Sequence
from hashlib import sha256
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import Tensor

from src.tennis_scene.analytics.ingest.input_files import file_sha256

from ..features.inputs import Row
from ..generate_dataset.dataset import publish
from .schemes import Parts, Scheme

# Raise it with any change of what the codes of Q1 mean, too. Q1 has no constants whose
# SHA-256 would differ, so nothing else tells its old files from new ones.
FORMAT = "mono-scene-fm-grid-v1"


def tensors_sha256(parts: Parts) -> str:
    """Of the names, types, shapes and bytes."""
    digest = sha256()
    for name, value in sorted(parts.items()):
        digest.update(f"{name} {value.dtype} {tuple(value.shape)}\n".encode())
        flat = value.detach().cpu().contiguous().view(-1).view(torch.uint8)
        digest.update(flat.numpy().tobytes())
    return digest.hexdigest()


def header(name: str, scheme: Scheme, shape: Sequence[int], source_sha256: str) -> Row:
    return dict(
        format=FORMAT,
        scheme=name,
        shape=list(shape),
        source_sha256=source_sha256,  # of the file with the BF16 grid
        constants_sha256=tensors_sha256(scheme.constants()),
    )


def save(path: Path, head: Row, parts: Parts) -> str:
    """The SHA-256 of the file, which the reader has to name."""
    text = {"grid": json.dumps(head, sort_keys=True)}
    with publish(path, file=True, shared=True) as pending:
        save_file({k: v.cpu().contiguous() for k, v in parts.items()}, pending, text)
    found: str = file_sha256(path)
    return found


def load(path: Path, head: Row, digest: str) -> Parts:
    if file_sha256(path) != digest:
        raise ValueError(f"{path}: SHA-256 mismatch")
    with safe_open(path, framework="pt", device="cpu") as reader:
        found = json.loads(reader.metadata()["grid"])
        if found != head:
            raise ValueError(f"{path}: {found}, expected {head}")
        names = list(reader.keys())  # it is no dict
        return {name: reader.get_tensor(name) for name in names}


def decoded(scheme: Scheme, parts: Parts, head: Row) -> Tensor:
    grid = scheme.decode(parts)
    if list(grid.shape) != head["shape"] or grid.dtype != torch.bfloat16:
        raise ValueError(f"{grid.dtype} {tuple(grid.shape)}, expected {head['shape']}")
    return grid
