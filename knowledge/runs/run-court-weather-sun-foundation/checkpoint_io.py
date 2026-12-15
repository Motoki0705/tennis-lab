"""Write a complete local Lightning checkpoint without buffering the archive in RAM."""

from __future__ import annotations

import os
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import torch
from lightning_fabric.plugins.io import TorchCheckpointIO

CHECKPOINT_WRITER = "atomic_local_file"


class DirectCheckpointIO(TorchCheckpointIO):
    def save_checkpoint(
        self,
        checkpoint: dict[str, Any],
        path: str | Path,
        storage_options: Any | None = None,
    ) -> None:
        if storage_options is not None or "://" in str(path):
            raise ValueError("Direct checkpoint writes require a local file.")
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=destination.parent, prefix=".checkpoint-") as work:
            staged = Path(work) / destination.name
            with staged.open("xb") as stream:
                torch.save(checkpoint, stream)
                stream.flush()
                os.fsync(stream.fileno())
            staged.replace(destination)
