"""Read checkpoint metadata pinned by the serving registry."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from src.utils.inference_benchmark_inputs import read_pinned_bytes

from .registry.datasets import asset_path
from .registry.schema import Pin, Sha256


class Checkpoint(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    schema_version: Literal[1]
    identity: dict[str, Any]
    progress: dict[str, Any]
    files: dict[str, Sha256]

    @classmethod
    def load(cls, root: Path, pin: Pin) -> Checkpoint:
        checkpoint: Checkpoint = cls.model_validate_json(
            read_pinned_bytes(asset_path(root, pin.path), pin.sha256)
        )
        return checkpoint
