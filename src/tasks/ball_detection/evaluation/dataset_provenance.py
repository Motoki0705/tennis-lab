"""Split provenance for evaluation datasets."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from torch.utils.data import Dataset

from src.tasks.ball_detection.checkpoints.provenance import git_commit
from src.tasks.ball_detection.configuration import as_mapping
from src.tasks.ball_detection.data.sequences import SequenceDataset


def build_split_provenance(
    *,
    data_config: Any,
    split: str,
    dataset: Dataset[Any],
) -> dict[str, Any]:
    """Record split identity without reading train annotations or images."""
    if isinstance(dataset, SequenceDataset):
        return dict(**dataset.inputs.identity, split=split, sample_count=len(dataset),
                    git_commit=git_commit(), num_frames=dataset.num_frames,
                    data=as_mapping(data_config, path="data"))
    raise TypeError(f"No split provenance for dataset type {type(dataset).__name__}")


def sha256_file(path: str | Path) -> str:
    """Return a streaming SHA-256 digest for provenance and resume checks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


__all__ = ["build_split_provenance", "sha256_file"]
