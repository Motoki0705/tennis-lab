"""Review counts and navigation preserve missing/estimated label semantics."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.tasks.ball_detection.visualization.inference.service import (
    DetectionRequestError,
)
from tests.support.tasks.ball_detection.quality import quality_service
from tests.support.tasks.ball_detection.web import (
    frame,
    write_web_clip,
)


def test_catalog_counts_frames_separately_from_instances_and_stale_metadata(tmp_path: Path) -> None:
    service = quality_service(tmp_path)
    overview = service.catalog()["datasets"][0]["overview"]
    assert overview["dataset"] == "web"
    assert overview["clips"] == 2
    assert overview["counts"]["frames"] == 12
    assert {key: overview["counts"][key] for key in (
        "scored_positive", "scored_negative", "reference", "unreviewed",
    )} == {"scored_positive": 3, "scored_negative": 4, "reference": 4, "unreviewed": 1}
    assert overview["counts"]["observed"] == 4
    assert overview["point_counts"]["observed"] == 5
    assert overview["counts"]["context"] == overview["counts"]["segment_break"] == 1
    assert overview["splits"]["train"] == {"clips": 1, "frames": 10, "groups": 1}
    assert overview["splits"]["test"] == {"clips": 1, "frames": 2, "groups": 1}
    sources = {source["id"]: source for source in overview["sources"]}
    assert sources["web"]["counts"]["frames"] == 12
    assert sources["web"]["splits"]["test"]["frames"] == 2


def test_review_jump_positions_and_frame_states_are_row_aligned(tmp_path: Path) -> None:
    service = quality_service(tmp_path)
    scene = "web::chat_annotation/video__clip"
    review = service.review(scene)
    assert review["source"] == "web" and review["split"] == "train"
    assert review["positions"]["reference"] == [1, 2, 3, 7]
    assert review["positions"]["unresolved"] == [3, 7]
    assert review["positions"]["scored_negative"] == [4, 5]
    assert review["positions"]["unreviewed"] == [6]
    assert review["positions"]["context"] == [9]
    items = service.preview(scene, count=10)["items"]
    assert items[3]["review"]["point_kinds"] == ["unresolved"]
    assert not items[3]["gt"]["points"][0]["visible"]
    assert items[4]["review"]["supervision"] == "scored_negative"
    assert items[6]["review"]["supervision"] == "unreviewed"
    assert items[6]["gt"]["points"] == []
    assert items[7]["review"]["supervision"] == "reference"
    assert items[7]["review"]["point_kinds"] == ["observed", "unresolved"]
    # Context/segment flags do not silently change the canonical supervision.
    assert items[9]["review"] == {
        "supervision": "scored_positive", "point_kinds": ["observed"],
        "context": True, "segment_break": True, "event": "unlabeled", "time_seconds": 0.3,
    }


def test_clip_filters_compose_before_pagination_and_keep_source_metadata(tmp_path: Path) -> None:
    service = quality_service(tmp_path)
    result = service.scenes("web", split="train", review_state="unresolved")
    assert result["total"] == 1
    assert result["items"][0]["review"]["counts"]["unresolved"] == 2
    assert service.scenes("web", offset=1, split="train", review_state="unresolved")["items"] == []
    assert service.scenes("web", split="test", review_state="reference")["total"] == 0
    assert service.scenes("web", source="web", split="test", review_state="scored_negative")["total"] == 1
    with pytest.raises(DetectionRequestError, match="Unknown source"):
        service.scenes("web", source="unknown")
    with pytest.raises(DetectionRequestError, match="Unknown split"):
        service.scenes("web", split="unknown")
    with pytest.raises(DetectionRequestError, match="Unknown review_state"):
        service.scenes("web", review_state="unknown")


def test_catalog_refresh_replaces_annotation_counts_and_jump_targets(tmp_path: Path) -> None:
    service = quality_service(tmp_path)
    scene = "web::chat_annotation/video__clip"
    assert service.review(scene)["positions"]["unresolved"] == [3, 7]
    write_web_clip(tmp_path / "data/ball_detection/web", "chat_annotation/video__clip", [frame(0)])
    overview = service.catalog()["datasets"][0]["overview"]
    assert overview["counts"]["frames"] == 3
    assert overview["counts"]["reference"] == 0
    assert service.review(scene)["positions"]["unresolved"] == []


def test_short_gaps_respect_breaks_track_and_time(tmp_path: Path) -> None:
    from dataclasses import replace

    from tests.support.tasks.ball_detection.web import ball

    service = quality_service(tmp_path)
    missing = ball("unresolved", None)
    write_web_clip(tmp_path / "data/ball_detection/web", "chat_annotation/quality__sample", [
        frame(0, ball()), replace(frame(1, missing), notes="中心不明"), frame(2, missing), frame(3, ball()),
        frame(4, missing), frame(5, ball(track="another")),
        frame(6, missing), replace(frame(7, ball(track="another")), segment_break=True),
        frame(8, missing), frame(10, ball(track="another")),
        frame(11), replace(frame(12), is_target=False),
    ])
    service.review_catalog()
    scene = "web::chat_annotation/quality__sample"
    review = service.review(scene)
    assert review["positions"]["short_gap"] == [1, 2]
    assert review["positions"]["empty_target"] == [10]
    assert service.preview(scene, 1)["items"][0]["review"]["note"] == "中心不明"
    assert service.scenes("web", review_state="short_gap", browse=True)["items"][0]["id"] == scene
