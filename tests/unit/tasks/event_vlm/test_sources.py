from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest

from src.tasks.event_vlm import sources
from src.tasks.event_vlm.context import context_report
from src.tasks.event_vlm.schema import Asset, GroundTruth, Split
from src.tasks.event_vlm.sources import (
    SourceSpan,
    V4Clip,
    require_disjoint_splits,
)


def test_split_isolation_keeps_touching_clips_and_rejects_frame_leakage() -> None:
    train = SourceSpan("session/cam0", "a", "train", 0, 24)
    test = SourceSpan("session/cam0", "b", "test", 24, 44)
    require_disjoint_splits(
        [test, train, SourceSpan("session/cam1", "a", "train", 1, 30)]
    )
    with pytest.raises(ValueError, match="overlap across splits"):
        require_disjoint_splits([test, SourceSpan("session/cam0", "a", "train", 0, 25)])
    with pytest.raises(ValueError, match="disagree on split"):
        require_disjoint_splits([test, SourceSpan("session/cam1", "b", "val", 0, 14)])


def test_window_selection_reads_only_training_annotation_documents(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    benchmark = SimpleNamespace(
        root=tmp_path,
        splits={"train": ["train-clip"], "val": ["val-clip"], "test": ["test-clip"]},
        clips={
            key: {"clip_id": key} for key in ("train-clip", "val-clip", "test-clip")
        },
    )
    monkeypatch.setattr(sources.MeijiBenchmark, "load", lambda *_args: benchmark)
    asset = Asset(path="clip.json", sha256="a" * 64)
    opened: list[str] = []

    def read_clip(_root: Path, row: dict[str, str], split: Split) -> V4Clip:
        opened.append(row["clip_id"])
        events = (
            GroundTruth(
                event_id="serve",
                original_frame=42,
                kind="shot",
                subtype="serve_overhead",
                annotation_status="certain",
            ),
            GroundTruth(
                event_id="bounce",
                original_frame=66,
                kind="bounce",
                subtype="bounce",
                annotation_status="certain",
            ),
        )
        return V4Clip(
            row["clip_id"],
            split,
            100,
            (),
            asset,
            asset,
            asset,
            events,
            np.ones(100, dtype=bool),
            {
                "events": [
                    {
                        "id": "serve",
                        "frame": 42,
                        "kind": "shot",
                        "subtype": "serve_overhead",
                        "frame_window_checked": [25, 57],
                    },
                    {
                        "id": "bounce",
                        "frame": 66,
                        "kind": "bounce",
                        "subtype": "bounce",
                    },
                ]
            },
            (),
        )

    monkeypatch.setattr(sources, "_read_v4_clip", read_clip)
    _, training = sources.read_v4(tmp_path, split="train")
    assert opened == ["train-clip"]
    measured = context_report(training)
    assert (measured["split"], measured["event_count"]) == ("train", 2)
    gaps = cast(
        dict[str, dict[str, int | float]], measured["distributions_native_frames"]
    )
    assert gaps["adjacent_events"]["max"] == 24
    assert gaps["serve_checked_before"]["max"] == 17
    with pytest.raises(ValueError, match="requires train clips"):
        context_report((*training, replace(training[0], split="val")))
