"""Strict SEVA camera-layer parameter selection and checkpoint I/O."""

from __future__ import annotations

import hashlib
from pathlib import Path

import torch
from safetensors import safe_open
from torch import Tensor, nn

from .sources import SEVA_COMMIT

BLOCKS = (9, 10, 11)
FT_512_PATH = (
    "outputs/synthetic_data_generation/train/i5058-seva/e003-a02/camera.safetensors"
)
FT_512_SHA256 = "15decc3e4f03a9fc821b8fd9d509d292092d0ebe95c671f0e213ea595f3319c6"
FT_CHECKPOINTS = {
    "ft-512": (FT_512_PATH, FT_512_SHA256),
    "ft-lines-512": (
        "outputs/synthetic_data_generation/train/i5058-seva/e003-a04/camera.safetensors",
        "778f8234452392e0dbd823f20bcaf157f5a284e2e6aadfff31c9fbbc804c36a5",
    ),
}


def camera_parameters(net: nn.Module) -> dict[str, nn.Parameter]:
    expected = {
        f"output_blocks.{block}.0.dense_emb_layers.0.{key}"
        for block in BLOCKS
        for key in ("weight", "bias")
    }
    params = {name: param for name, param in net.named_parameters() if name in expected}
    if set(params) != expected:
        raise ValueError("Incomplete camera parameter set")
    return params


def restore(params: dict[str, nn.Parameter], state: dict[str, Tensor]) -> None:
    if set(params) != set(state):
        raise ValueError("Unexpected camera tensor names")
    for name, p in params.items():
        x = state[name]
        if x.shape != p.shape or x.dtype != p.dtype or not torch.isfinite(x).all():
            raise ValueError(f"Bad camera tensor: {name}")
    with torch.no_grad():
        for name, p in params.items():
            p.copy_(state[name])


def snapshot(params: dict[str, nn.Parameter]) -> dict[str, Tensor]:
    return {
        key: p.detach().to(device="cpu", copy=True).contiguous()
        for key, p in params.items()
    }


def load_camera_weights(
    net: nn.Module, path: Path, expected_sha256: str, *, lines: bool = False
) -> None:
    """Fail before sampling if the delta does not belong to this SEVA revision."""
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected_sha256:
        raise ValueError("Camera checkpoint SHA-256 mismatch")
    params = camera_parameters(net)
    with safe_open(path, framework="pt", device="cpu") as f:
        purpose = "camera and projected lines" if lines else "camera fine-tuning"
        if f.metadata() != {"seva": SEVA_COMMIT, "purpose": purpose}:
            raise ValueError("Unexpected camera checkpoint metadata")
        if set(f.keys()) != set(params):
            raise ValueError("Unexpected camera tensor names")
        state = {key: f.get_tensor(key) for key in params}
    restore(params, state)
    if any(
        not torch.equal(value, state[key]) for key, value in snapshot(params).items()
    ):
        raise RuntimeError("Camera checkpoint did not load exactly")
