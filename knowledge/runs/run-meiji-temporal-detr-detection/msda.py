"""Pinned upstream loading and the Torch precision boundary for MSDA sampling."""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import torch
import yaml
from numpy.typing import NDArray
from sequence_contract import RawRows, TrackRows
from torch import Tensor, nn

from src.submodules.models.dino.extension import (
    load_dino_extension,
    validate_dino_extension,
)
from src.utils.checksum import dual_sha256

DINO_MSDA_SHA256 = "e4effe790b4cd9b47d45cf68bbc26958d1be658574fc7a1dd84089b4dc647f3f"
MODEL_SEED = 42
_EXTENSION_NAME = "MultiScaleDeformableAttention"
_CPU_IMPORT_MARKER = ModuleType(_EXTENSION_NAME)


@dataclass(frozen=True)
class PinnedAssets:
    source_commit: str
    checkpoint_sha256: str
    config_path: str
    config_sha256: str

    def verify(self, upstream: Path, weights: Path) -> dict[str, Any]:
        git = ["git", "-C", str(upstream)]
        root = subprocess.check_output(
            [*git, "rev-parse", "--show-toplevel"], text=True
        ).strip()
        head = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
        changes = subprocess.check_output([*git, "status", "--porcelain"], text=True)
        if (
            Path(root).resolve() != upstream.resolve()
            or head != self.source_commit
            or changes
        ):
            raise ValueError(
                f"Expected clean upstream checkout at {self.source_commit}: {upstream}"
            )
        config = upstream / self.config_path
        for path, expected in (
            (weights, self.checkpoint_sha256),
            (config, self.config_sha256),
        ):
            if dual_sha256(path) != expected:
                raise ValueError(f"SHA-256 mismatch: {path}")
        settings = yaml.safe_load(config.read_text())
        if not isinstance(settings, dict):
            raise ValueError(f"Expected a configuration mapping: {config}")
        return settings

    def describe(self) -> dict[str, str]:
        return {
            "source_commit": self.source_commit,
            "weight_sha256": self.checkpoint_sha256,
            "config_path": self.config_path,
            "config_sha256": self.config_sha256,
        }


@contextmanager
def upstream_imports(upstream: Path, packages: tuple[str, ...]) -> Iterator[None]:
    """Reject already-imported names from another checkout or package."""
    root = upstream.resolve(strict=True)

    def check_loaded_packages() -> None:
        for name, module in tuple(sys.modules.items()):
            if name.split(".", maxsplit=1)[0] not in packages:
                continue
            filename = getattr(module, "__file__", None)
            locations = (
                (filename,)
                if filename is not None
                else tuple(getattr(module, "__path__", ()))
            )
            if not locations or any(
                not Path(path).resolve().is_relative_to(root) for path in locations
            ):
                raise RuntimeError(
                    f"{name!r} is loaded from outside {root}; use a fresh process"
                )

    check_loaded_packages()
    sys.path.insert(0, str(root))
    try:
        yield
        check_loaded_packages()
    finally:
        sys.path.remove(str(root))


@dataclass(frozen=True)
class TorchRuntime:
    device: torch.device
    backend: str
    extension_sha256: str = DINO_MSDA_SHA256

    def __post_init__(self) -> None:
        if self.backend not in {"pt32", "pt16"} or self.device.type not in {
            "cpu",
            "cuda",
        }:
            raise ValueError("Expected pt32 on CPU or CUDA, or pt16 on CUDA")
        if self.backend == "pt16" and self.device.type != "cuda":
            raise ValueError(
                "pt16 requires CUDA; CPU FP32 is an explicit diagnostic backend"
            )

    def extension(self) -> ModuleType | None:
        if self.device.type == "cpu":
            # The official modules import the extension eagerly. This marker
            # has no native entrypoints and permits only the explicit reference.
            if (
                sys.modules.setdefault(_EXTENSION_NAME, _CPU_IMPORT_MARKER)
                is not _CPU_IMPORT_MARKER
            ):
                raise RuntimeError(
                    "CPU reference requires a process without a loaded CUDA MSDA module"
                )
            return None
        path = os.environ.get("TENNIS_LAB_DINO_EXTENSION")
        if path is None or not Path(path).is_absolute():
            raise ValueError(
                "Set TENNIS_LAB_DINO_EXTENSION to a verified absolute binary path"
            )
        if dual_sha256(path) != self.extension_sha256:
            raise ValueError(f"DINO MSDA SHA-256 mismatch: {path}")
        validate_dino_extension()
        extension: ModuleType = load_dino_extension()
        return extension

    def autocast(self) -> torch.autocast:
        return torch.autocast(
            self.device.type, dtype=torch.float16, enabled=self.backend == "pt16"
        )

    def describe(self) -> dict[str, Any]:
        return {
            "precision": {
                "device": str(self.device),
                "torch_version": str(torch.__version__),
                "torch_cuda_version": torch.version.cuda,
                "amp": "float16" if self.backend == "pt16" else None,
                "query_update_and_lifecycle": "float32",
                "msda_sampling": "cuda_float32"
                if self.device.type == "cuda"
                else "upstream_cpu_reference_float32",
                "extension_sha256": self.extension_sha256
                if self.device.type == "cuda"
                else None,
            },
            "randomness": {
                "model_construction_seed": MODEL_SEED,
                "eval_mode": True,
                "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
                "cudnn_deterministic": torch.backends.cudnn.deterministic,
                "cudnn_benchmark": torch.backends.cudnn.benchmark,
                "float32_matmul_precision": torch.get_float32_matmul_precision(),
            },
        }


def sample_float32(
    kernel: Callable[[Tensor, Tensor, Tensor, Tensor, Tensor, int], Tensor],
    value: Tensor,
    shapes: Tensor,
    starts: Tensor,
    locations: Tensor,
    weights: Tensor,
    step: int,
) -> Tensor:
    """Keep floating CUDA operands and output in FP32 across the native call."""
    with torch.autocast(device_type=value.device.type, enabled=False):
        return kernel(
            value.float().contiguous(),
            shapes.contiguous(),
            starts.contiguous(),
            locations.float().contiguous(),
            weights.float().contiguous(),
            step,
        )


def bind_sampling(functions: ModuleType, extension: ModuleType | None) -> None:
    def sample(
        value: Tensor,
        shapes: Tensor,
        starts: Tensor,
        locations: Tensor,
        weights: Tensor,
        step: int,
    ) -> Tensor:
        if extension is not None:
            return sample_float32(
                extension.ms_deform_attn_forward,
                value,
                shapes,
                starts,
                locations,
                weights,
                step,
            )
        if value.device.type != "cpu" or value.dtype != torch.float32:
            raise ValueError("upstream reference sampling requires CPU float32 input")
        result: Tensor = functions.ms_deform_attn_core_pytorch(
            value, shapes, locations, weights
        )
        return result

    functions.MSDeformAttnFunction.apply = staticmethod(sample)


def build_model(build: Callable[..., nn.Module], config: dict[str, Any]) -> nn.Module:
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(MODEL_SEED)
        return build(config)


def pixel_xyxy(boxes: Tensor, image_hw: tuple[int, int]) -> Tensor:
    height, width = image_hw
    centers, half_sizes = boxes[..., :2], boxes[..., 2:] * 0.5
    return torch.cat(
        (centers - half_sizes, centers + half_sizes), dim=-1
    ) * boxes.new_tensor([width, height, width, height])


def decoder_rows(
    logits: Tensor,
    boxes: Tensor,
    mask: Tensor,
    det_count: int,
    image_hw: tuple[int, int],
) -> tuple[RawRows, NDArray[np.int64]]:
    if logits.ndim != 3 or logits.shape[0] != 1 or logits.shape[2] != 1:
        raise ValueError("Expected one batch and one person class for decoder logits")
    queries = logits.shape[1]
    if (
        boxes.shape != (1, queries, 4)
        or mask.shape != (1, queries)
        or mask.dtype != torch.bool
        or not 0 <= det_count <= queries
    ):
        raise ValueError("Decoder box shape, query mask or det query count is invalid")
    valid = ~mask[0]
    valid_logits = logits[0, valid, 0].float()
    if not torch.isfinite(valid_logits).all():
        raise ValueError("Decoder produced a nonfinite logit for a valid query")
    slots = valid.cpu().numpy().nonzero()[0]
    lookup = np.full(queries, -1, dtype=np.int64)
    lookup[slots] = np.arange(len(slots), dtype=np.int64)
    return RawRows(
        pixel_xyxy(boxes[0, valid].float(), image_hw).cpu().numpy(),
        valid_logits.sigmoid().cpu().numpy(),
        (slots >= det_count).astype(np.uint8),
    ), lookup


def linked_tracks(
    boxes: NDArray[np.float32],
    scores: NDArray[np.float32],
    ids: NDArray[np.int64],
    query_by_id: dict[int, int],
    lookup: NDArray[np.int64],
) -> TrackRows:
    """Translate native query slots to compact raw indices without box matching."""
    slots = np.array([query_by_id[int(track_id)] for track_id in ids], dtype=np.int64)
    if np.any((slots < 0) | (slots >= len(lookup))) or np.any(lookup[slots] < 0):
        raise ValueError(
            "An emitted decoder-backed track refers to an invalid query slot"
        )
    return TrackRows(
        boxes, scores, ids, np.zeros(len(ids), dtype=np.uint8), lookup[slots]
    )
