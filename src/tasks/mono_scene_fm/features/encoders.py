"""Frozen E005 backbones. Use official sources in clean external checkouts."""

from __future__ import annotations

import importlib
import subprocess
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from types import ModuleType
from typing import Any
from unittest.mock import patch

import torch
from safetensors import safe_open
from torch import Tensor, nn

from src.tennis_scene.analytics.ingest.input_files import file_sha256
from src.utils.models.loading.dinov3 import (
    load_dinov3_backbone,
    require_dinov3_patch_tokens,
)

from .backbones import ENCODERS, SIZES, VJEPA, Backbone
from .inputs import Row
from .prefill import differences


def _package(name: str, path: Path) -> None:
    # Only expose the official encoder sources. In particular, DA3 model/__init__
    # would otherwise import the renderer, geometry and camera heads.
    if name in sys.modules or not path.is_dir():
        raise ImportError(
            f"Expected an unused package name and pinned path: {name}, {path}"
        )
    namespace = ModuleType(name)
    namespace.__path__ = [str(path)]
    sys.modules[name] = namespace


def _vjepa(repo: Path, checkpoint: Path, name: str) -> nn.Module:
    # The upstream app imports src.utils.tensors and src.masks.utils. Keep
    # tennis-lab's own src and src.utils packages in place.
    _package("src.masks", repo / "src/masks")
    _package("app", repo / "app")
    _package("app.vjepa_2_1", repo / "app/vjepa_2_1")
    _package("app.vjepa_2_1.models", repo / "app/vjepa_2_1/models")
    import src.utils

    if "src.utils.tensors" in sys.modules:
        raise ImportError("Unexpected src.utils.tensors")
    with patch.object(
        src.utils, "__path__", [str(repo / "src/utils"), *src.utils.__path__]
    ):
        vit = importlib.import_module("app.vjepa_2_1.models.vision_transformer")
    # facebookresearch/vjepa2 src/hub/backbones.py, without the predictor.
    architecture, entry = VJEPA[name]
    model = getattr(vit, architecture)(
        patch_size=16,
        img_size=(384, 384),
        num_frames=64,
        tubelet_size=2,
        use_sdpa=True,
        use_SiLU=False,
        wide_SiLU=True,
        uniform_power=False,
        use_rope=True,
        img_temporal_dim_size=1,
        interpolate_rope=True,
        handle_nonsquare_inputs=True,
    )
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)[entry]
    keys = {
        k.removeprefix("module.").removeprefix("backbone."): v for k, v in state.items()
    }
    if len(keys) != len(state):
        raise ValueError("Duplicate V-JEPA weights")
    model.load_state_dict(keys, strict=True)
    return model


def _da3(repo: Path, checkpoint: Path) -> nn.Module:
    package = repo / "src/depth_anything_3"
    for suffix in ("", "utils", "model", "model/dinov2"):
        _package(
            ("depth_anything_3/" + suffix).rstrip("/").replace("/", "."),
            package / suffix,
        )
    vit = importlib.import_module("depth_anything_3.model.dinov2.dinov2")
    model = vit.DinoV2(
        name="vitl",
        out_layers=[23],
        alt_start=8,
        qknorm_start=8,
        rope_start=8,
        cat_token=True,
    )
    # DA3-LARGE-1.1's model.backbone is the complete DINOv2 encoder. Skip
    # the camera and depth prediction heads, which never supply input features.
    with safe_open(checkpoint, framework="pt", device="cpu") as reader:
        prefix = "model.backbone."
        weights = {
            k.removeprefix(prefix): reader.get_tensor(k)
            for k in reader.keys()  # noqa: SIM118 - safe_open has no __iter__
            if k.startswith(prefix)
        }
        model.load_state_dict(weights, strict=True)
    return model


def load(config: Backbone, cache: Path) -> tuple[Any, Row]:
    name = config.name
    revision, digest = ENCODERS[name]
    repo = (
        Path("third_party/dinov3")
        if name == "dinov3"
        else cache / "encoder-code" / ("vjepa" if name in VJEPA else name)
    ).resolve(strict=True)
    git = ["git", "-C", str(repo)]
    if subprocess.check_output(
        [*git, "rev-parse", "HEAD"], text=True
    ).strip() != revision or subprocess.check_output([*git, "status", "--porcelain"]):
        raise ValueError(f"Unpinned or dirty encoder code: {repo}")
    # Identify the exact file by content, irrespective of its staging name.
    root = cache / "encoders"
    paths = [p for p in root.rglob("*") if p.suffix in {".pth", ".pt", ".safetensors"}]
    if name in SIZES:
        paths = [p for p in paths if p.stat().st_size == SIZES[name]]
    path = next((p for p in paths if file_sha256(p) == digest), None)
    if path is None:
        raise ValueError(f"No matching {name} checkpoint SHA-256 under {root}")
    if name == "dinov3":
        model = load_dinov3_backbone(
            repository_path=repo,
            checkpoint_path=path.resolve(),
            backbone_name=config.spec.backbone,
            strict=True,
        ).module
    elif name in VJEPA:
        model = _vjepa(repo, path, name)
    else:
        model = _da3(repo, path)
    return model, dict(
        model_files_sha256=digest,
        normalization="ImageNet RGB",
        input_width=756 if name == "da3" else 768,
    )


def normalize(rgb: Tensor, width: int) -> Tensor:
    if (
        rgb.dtype != torch.uint8
        or rgb.shape[1:] != (448, 768, 3)
        or width not in (756, 768)
    ):
        raise ValueError("Expected original 448x768 RGB")
    x = rgb.permute(0, 3, 1, 2).float() / 255
    if width == 756:
        x = torch.nn.functional.interpolate(x, size=(448, 756), mode="area")
    return (
        x - x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
    ) / x.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]


def forward(config: Backbone, model: Any, rgb: Tensor) -> Tensor:
    """Return grids in [time,row,column,channel] order, never class tokens."""
    spec = config.spec
    h, w = spec.grid
    x = normalize(rgb, 756 if config.name == "da3" else 768)
    shape = spec.shape(len(x))
    if config.name == "dinov3":
        patches = require_dinov3_patch_tokens(
            model.forward_features(x),
            expected_batch_size=len(x),
            expected_embed_dim=spec.channels,
            expected_num_tokens=h * w,
        )
    elif config.name == "da3":
        # One view per batch item. No reference-view selection across frames.
        ((patches, _),), _ = model(x.unsqueeze(1))
        if patches.shape != (len(x), 1, h * w, spec.channels):
            raise ValueError("Unexpected DA3 backbone output")
    elif config.name in VJEPA:
        if len(x) > 1 and len(x) % 2:
            raise ValueError("Odd V-JEPA tail must use the native image embedding")
        patches = model(x.transpose(0, 1).unsqueeze(0))
        if patches.shape != (1, shape[0] * h * w, spec.channels):
            raise ValueError("Unexpected V-JEPA time/row/column grid")
    else:
        raise ValueError(config.name)
    return patches.reshape(shape).to(dtype=torch.bfloat16)


def windows(n: int, size: int) -> Iterator[tuple[int, int, int, int]]:
    """Half-open frame offsets: window start/end, retained start/end."""
    if n < 1 or size < 8 or size % 8:
        raise ValueError("Expected a nonempty clip and pair-aligned quarters")
    even = n - n % 2
    margin = size // 4
    start = 0
    while start < even:
        end = min(start + size, even)
        yield (
            start,
            end,
            start + margin if start else 0,
            end if end == even else end - margin,
        )
        if end == even:
            break
        start += size // 2
    if even < n:
        # vit_gigantic_xformers uses its trained patch_embed_img for T=1.
        yield even, n, even, n


def whole_windows(
    n: int, size: int, stride: int
) -> Iterator[tuple[int, int, int, int]]:
    """As ``windows``, but the last one ends with the clip and is as long as the others.

    Two neighbours share ``size - stride`` frames, and each keeps its half of them.
    """
    if n < 1 or size % 2 or stride % 2 or not 0 < stride < size or (size - stride) % 4:
        raise ValueError("Expected windows of whole pairs that share pairs evenly")
    even, margin = n - n % 2, (size - stride) // 2
    start = kept = 0
    while kept < even:
        start = min(start, max(even - size, 0))
        end = min(start + size, even)
        right = end if end == even else end - margin
        yield start, end, kept, right
        start, kept = start + stride, right
    if even < n:
        yield even, n, even, n


def video_windows(config: Backbone, n: int) -> list[tuple[int, int, int, int]]:
    if config.stride is None:
        return list(windows(n, config.chunk))
    return list(whole_windows(n, config.chunk, config.stride))


def encode_video(
    config: Backbone,
    frames: int,
    encode: Callable[[int, int], Tensor],
    *,
    device: torch.device | None = None,
    seams: bool = True,
) -> tuple[Tensor, Row]:
    """The grid of a clip, on the CPU unless ``device`` says otherwise.

    ``seams`` compares the windows where they overlap. It costs a wait for the GPU.
    """
    if config.spec.kind == "image":
        parts = [
            (i, min(i + config.chunk, frames), i, min(i + config.chunk, frames))
            for i in range(0, frames, config.chunk)
        ]
    else:
        parts = video_windows(config, frames)
    stride = config.spec.frame_stride
    result = torch.empty(config.spec.shape(frames), dtype=torch.bfloat16, device=device)
    overlap = []
    previous = None
    cursor = 0
    for start, end, left, right in parts:
        x = encode(start, end)
        if (
            list(x.shape) != config.spec.shape(end - start)
            or x.dtype != result.dtype
            or left != cursor
        ):
            raise ValueError("Broken temporal or spatial grid")
        if seams and previous is not None:
            offset, old = previous
            count = (offset + len(old) * stride - start) // stride
            if count > 0:
                overlap.append(
                    dict(
                        start_frame=start,
                        shared_grids=count,
                        **differences(old[-count:], x[:count]),
                    )
                )
        previous = (start, x)
        kept = x[(left - start) // stride : (right - start + stride - 1) // stride]
        result[left // stride : (right + stride - 1) // stride].copy_(kept)
        cursor = right
    if cursor != frames:
        raise ValueError("Missing frames")
    return result, dict(
        windows=[list(p) for p in parts],
        overlap=overlap,
        singleton_frame=frames - 1 if stride == 2 and frames % 2 else None,
    )
