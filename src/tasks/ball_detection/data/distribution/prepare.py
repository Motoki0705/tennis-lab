"""Distribute a complete source or a selection of its split units."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from src.tasks.ball_detection.data.datasets.reader import BallDataset
from src.tasks.ball_detection.data.datasets.writer import dataset_writer


def prepare_distribution(
    dataset: BallDataset, destination: Path, *, clip_ids: Sequence[str] | None = None
) -> str:
    """Copy the selected files byte for byte. Never link or mutate the source."""
    if not destination.is_absolute() or destination.is_symlink():
        raise ValueError("Expected an absolute destination without symlinks")
    output = destination.resolve()
    if output.is_relative_to(dataset.root) or dataset.root.is_relative_to(output):
        raise ValueError("Dataset and distribution must be separate")
    ids = (
        list(clip_ids)
        if clip_ids is not None
        else [meta.clip_id for meta in dataset.clips]
    )
    selected = set(ids)
    if (
        not ids
        or len(ids) != len(selected)
        or selected - {meta.clip_id for meta in dataset.clips}
    ):
        raise ValueError("Expected a nonempty selection of unique dataset clip IDs")
    groups = {
        meta.clip_info
        for meta in dataset.clips
        if meta.clip_id in selected and meta.dataset == "meiji"
    }
    records = []
    for meta in dataset.clips:
        if meta.clip_id not in selected:
            if meta.dataset == "meiji" and meta.clip_info in groups:
                raise ValueError("All cameras of a Meiji clip must travel together")
            continue
        records.append((meta, dataset.split_of(meta.clip_id)))
    output.parent.mkdir(parents=True, exist_ok=True)
    with dataset_writer(output, dataset.dataset) as writer:
        for meta, _ in records:
            writer.copy_clip(dataset, meta.clip_id)
        digest = writer.finish(records)
        BallDataset(dataset.root, dataset.dataset, expected_digest=dataset.digest)
        writer.commit(digest)
        return digest
