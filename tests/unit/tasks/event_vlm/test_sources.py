import pytest

from src.tasks.event_vlm.schema import Asset, FrameClock
from src.tasks.event_vlm.sources import (
    SourceSpan,
    SourceView,
    from_web_annotation,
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


def test_web_adapter_uses_the_shared_annotation_fields_and_native_pts() -> None:
    view = SourceView(
        "wide",
        Asset(path="clip.mp4", sha256="a" * 64),
        FrameClock(first_pts=3000, pts_step=1001, time_base=(1, 30_000)),
        (1280, 720),
    )
    doc = {
        "schema": "meiji_event_labels.v2",
        "benchmark": "web-labels-v1",
        "clip_id": "web/rally",
        "fps": 30_000 / 1001,
        "frames": 50,
        "events": [
            {
                "id": "e1",
                "frame": 21,
                "kind": "net",
                "subtype": "net_fault",
                "status": "probable",
                "cameras": ["wide"],
            }
        ],
        "unlabelable": [{"start": 21, "end": 22}],
    }
    (candidate,) = from_web_annotation(
        doc,
        clip_id="web/rally",
        split="val",
        fps=(30_000, 1001),
        frames=50,
        camera_views=(view,),
    )
    assert candidate.source == "web_annotation"
    assert candidate.candidate_id == "web/rally/web_annotation/e1"
    assert candidate.camera_views[0].pts == 24_021
    assert candidate.annotation_coverage is False
    assert candidate.ground_truth is not None
    assert candidate.ground_truth.subtype == "net_fault"
    with pytest.raises(ValueError, match="pinned source grid"):
        from_web_annotation(
            doc,
            clip_id="web/rally",
            split="val",
            fps=(30_000, 1001),
            frames=49,
            camera_views=(view,),
        )
