from dataclasses import replace
from pathlib import Path
from typing import cast

import pytest

from src.tasks.event_vlm import sources
from src.tasks.event_vlm.context import context_report
from src.tasks.event_vlm.sources import (
    SourceSpan,
    require_disjoint_splits,
)
from src.tennis_scene.match_layout import MatchLayout
from src.utils.io import save_json_atomic
from tests.support.tennis_scene.video_dataset import write_clip_metadata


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
    tmp_path: Path,
) -> None:
    layout = MatchLayout(tmp_path / "match_001")
    for clip in ("clip_000", "clip_001", "clip_002"):
        write_clip_metadata(
            layout.root,
            layout.clip_id(clip),
            frames=100,
            cameras=4,
            fps=60_000 / 1_001,
            width=1920,
            height=1080,
        )
    save_json_atomic(
        {
            "schema_version": 1,
            "match_id": layout.match_id,
            "splits": {
                "train": ["clip_000"],
                "val": ["clip_001"],
                "test": ["clip_002"],
            },
        },
        layout.evaluation_splits_json,
    )
    save_json_atomic(
        {
            "schema_version": 1,
            "clip_id": layout.clip_id("clip_000"),
            "created_by": "Codex gpt-6.2-sol",
            "fps": 60_000 / 1_001,
            "num_frames": 100,
            "media_sha256": {f"cam{i}": str(i) * 64 for i in range(4)},
            "player_hint_camera": None,
            "excluded_events": [],
            "unlabelable": [],
            "events": [
                {
                    "id": "serve",
                    "frame": 42,
                    "kind": "shot",
                    "subtype": "serve_overhead",
                    "status": "certain",
                    "frame_window_checked": [25, 57],
                    "cameras": ["cam0"],
                    "evidence": "Racket contact.",
                    "frame_uncertainty": 1,
                },
                {
                    "id": "bounce",
                    "frame": 66,
                    "kind": "bounce",
                    "subtype": "bounce",
                    "status": "certain",
                    "cameras": ["cam1"],
                    "evidence": "Ground contact.",
                    "frame_uncertainty": 0,
                },
            ],
            "point_outcome": {
                "created_by": "Codex gpt-6.2-sol",
                "terminal_cause": "unknown",
                "serve_attempts": [],
            },
        },
        layout.ball_events_json("clip_000"),
    )

    match, training = sources.read_match_events(layout.root, split="train")
    assert match.splits["test"] == ["match_001/clip_002"]
    assert [clip.clip_id for clip in training] == ["match_001/clip_000"]
    assert training[0].assets[1][1].path == "clips/clip_000/media/cam1.mp4"
    measured = context_report(training)
    assert (measured["split"], measured["event_count"]) == ("train", 2)
    gaps = cast(
        dict[str, dict[str, int | float]], measured["distributions_native_frames"]
    )
    assert gaps["adjacent_events"]["max"] == 24
    assert gaps["serve_checked_before"]["max"] == 17
    with pytest.raises(ValueError, match="requires train clips"):
        context_report((*training, replace(training[0], split="val")))
