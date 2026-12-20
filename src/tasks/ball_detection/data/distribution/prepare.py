"""Distribute a complete source or a selection of its split units."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from src.tasks.ball_detection.data.datasets.contracts import (
    SOURCE_FILE,
    BallYoloOutside,
    ExternalClip,
    ExternalSource,
)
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
    source = None if dataset.source is None else _selected_source(dataset, dataset.source, selected)
    with dataset_writer(output, dataset.dataset) as writer:
        for meta, _ in records:
            writer.copy_clip(dataset, meta.clip_id)
        if source is not None:
            writer.sidecar(SOURCE_FILE, source)
        digest = writer.finish(records)
        BallDataset(dataset.root, dataset.dataset, expected_digest=dataset.digest)
        writer.commit(digest)
        return digest


def _selected_source(dataset: BallDataset, source: ExternalSource, selected: set[str]) -> ExternalSource:
    """An external dataset travels by whole recordings (its split units), each video
    with all its clips and its rows outside them; the release-level ``excluded`` stays."""
    clips = [meta for meta in dataset.clips if isinstance(meta, ExternalClip)]
    recordings = {meta.recording_id for meta in clips if meta.clip_id in selected}
    partial = sorted({meta.recording_id for meta in clips if meta.recording_id in recordings and meta.clip_id not in selected})
    if partial:
        raise ValueError(f"External datasets are distributed by whole recordings; select every clip of {partial[:5]}")
    videos = {meta.source_video for meta in clips if meta.recording_id in recordings}
    kept = tuple(
        outside
        for outside in source.outside_clips
        if outside.source_video in videos or (isinstance(outside, BallYoloOutside) and outside.recording_id in recordings)
    )
    chosen: ExternalSource = source.model_copy(update={"outside_clips": kept})
    return chosen
