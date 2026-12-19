"""Save an adapter and its resumable state as a single verified checkpoint."""

from __future__ import annotations

import json
from collections.abc import Collection, Mapping
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from typing import Any

import torch
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler

from src.tasks.ball_refiner_3d.post_training.dataset import sha256_file, verify_file
from src.tasks.base.training.random_state import (
    capture_random_state,
    restore_random_state,
)
from src.utils.io import write_json_atomic

ADAPTER_WEIGHTS = "adapter/adapter_model.safetensors"
ADAPTER_CONFIG = "adapter/adapter_config.json"
STATE = "state.pt"
CHECKPOINT_FILES = (ADAPTER_WEIGHTS, ADAPTER_CONFIG, STATE)


def save_checkpoint(
    directory: Path,
    model: Any,
    optimizer: Optimizer,
    scheduler: LRScheduler,
    identity: dict[str, Any],
    progress: dict[str, Any],
    *,
    extra_files: Mapping[str, Path] | None = None,
) -> None:
    if directory.exists():
        raise FileExistsError(directory)
    directory.parent.mkdir(parents=True, exist_ok=True)
    state = {
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "rng": capture_random_state(),
    }
    with TemporaryDirectory(dir=directory.parent) as temp:
        stage = Path(temp) / "checkpoint"
        stage.mkdir(mode=0o700)
        model.save_pretrained(
            stage / "adapter", safe_serialization=True, save_embedding_layers=False
        )
        (stage / "adapter" / "README.md").unlink(missing_ok=True)
        torch.save(state, stage / STATE)
        names = list(CHECKPOINT_FILES)
        for name, source in (extra_files or {}).items():
            relative = Path(name)
            if (
                relative.is_absolute()
                or ".." in relative.parts
                or name != relative.as_posix()
                or name in (*CHECKPOINT_FILES, "checkpoint.json")
            ):
                raise ValueError(f"Invalid extra checkpoint file name: {name!r}")
            destination = stage / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            copyfile(source, destination)
            names.append(name)
        files = {name: sha256_file(stage / name) for name in names}
        write_json_atomic(
            stage / "checkpoint.json",
            {
                "schema_version": 1,
                "identity": identity,
                "progress": progress,
                "files": files,
            },
        )
        stage.rename(directory)


def read_checkpoint(
    directory: Path,
    identity: dict[str, Any],
    *,
    extra_files: Collection[str] = (),
) -> dict[str, Any]:
    info = json.loads((directory / "checkpoint.json").read_bytes())
    if info["schema_version"] != 1 or info["identity"] != identity:
        raise ValueError(
            "Checkpoint does not match the resolved training settings and inputs"
        )
    if info["files"].keys() != set(CHECKPOINT_FILES).union(extra_files):
        raise ValueError("Incomplete checkpoint manifest")
    for path, digest in info["files"].items():
        verify_file(directory / path, digest)
    progress: dict[str, Any] = info["progress"]
    return progress


def restore_training_state(
    directory: Path,
    optimizer: Optimizer,
    scheduler: LRScheduler,
    *,
    reset_optimizer: bool = False,
) -> None:
    state = torch.load(directory / STATE, map_location="cpu", weights_only=True)
    optimizer_state = state["optimizer"]
    if reset_optimizer:
        optimizer_state["state"] = {}
    optimizer.load_state_dict(optimizer_state)
    scheduler.load_state_dict(state["scheduler"])
    restore_random_state(state["rng"])
