from __future__ import annotations

from fractions import Fraction
from pathlib import Path

from src.tasks.ball_detection.data.datasets.reader import BallDataset
from tests.support.tasks.ball_detection.data.datasets.dataset_fixtures import (
    meiji_4cam_root as meiji_4cam_root,
)
from tests.support.tasks.ball_detection.data.datasets.dataset_fixtures import (
    tracknet_root as tracknet_root,
)
from tests.support.tasks.ball_detection.data.datasets.dataset_fixtures import (
    web_root as web_root,
)
from tests.support.tasks.ball_detection.revision import fixed_revision as fixed_revision


def test_web_sample_preserves_order_and_empty_review(web_root: Path) -> None:
    dataset = BallDataset(web_root, "web")
    (metadata,) = dataset.split_clips("val")
    context, empty, outside = dataset.read_clip(metadata.clip_id)
    assert (
        context.dataset,
        context.recording_id,
        context.camera_id,
        context.split,
    ) == ("web", "source", None, "val")
    assert context.image_size == (13, 7)
    assert context.native_size == (26, 14)
    assert (context.pts, context.time_base, empty.pts) == (2, Fraction(1, 60), 8)
    assert (empty.source_frame_index, empty.source_pts, empty.source_time_base) == (
        72,
        112,
        Fraction(1, 120),
    )
    assert [point.track_id for point in context.balls] == ["b2", "b1"]
    assert context.balls[0].xy_image is None and context.balls[0].occluded
    assert context.balls[1].xy_image == (2.375, 3.25) and context.balls[
        1
    ].xy_native == (4.75, 6.5)
    assert not context.is_target and context.notes == "Context"
    assert context.events is None
    assert (
        empty.balls,
        empty.notes,
        empty.reviewed,
        empty.break_before,
        empty.absence_reason,
    ) == ((), "", True, True, None)
    assert (
        outside.balls[0].xy_image is None and outside.absence_reason == "out_of_frame"
    )
    assert empty.image.offset == context.image.length
    assert empty.image.read_bgr().shape == (7, 13, 3)
    assert empty.image.read_bgr()[2, 8].tolist() == [79, 79, 79]


def test_tracknet_csv_preserves_zero_vs_blank_and_old_border(
    tracknet_root: Path,
) -> None:
    dataset = BallDataset(tracknet_root, "tracknet")
    (metadata,) = dataset.clips
    assert (tracknet_root / metadata.annotation).read_text().splitlines()[1].split(
        ","
    ) == [
        "0",
        "0",
        "0000.jpg",
        "0",
        "0",
        "0",
        "",
        "",
        "",
        "",
        "unlabeled",
    ]
    invisible, hit = dataset.read_clip(metadata.clip_id)
    assert (
        invisible.balls,
        invisible.absence_reason,
        invisible.notes,
        invisible.reviewed,
    ) == ((), "not_visible", None, None)
    assert (hit.pts, hit.time_base, hit.event) == (1, Fraction(1, 30), "hit")
    (ball,) = hit.balls
    assert (ball.xy_native, ball.xy_image, ball.reported_visibility) == (
        (13.0, 4.0),
        (12.0, 4.0),
        2,
    )


def test_meiji_4cam_retains_offscreen_coordinates_sync_and_events(
    meiji_4cam_root: Path,
) -> None:
    dataset = BallDataset(meiji_4cam_root, "meiji")
    camera = dataset.read_clip("meiji/match_007/clip_001/cam2")
    sample = camera[0]
    (ball,) = sample.balls
    assert (ball.xy_native, ball.xy_image, ball.kind) == (
        (-1.5, 8.0),
        (-0.75, 4.0),
        "estimated",
    )
    assert (ball.reported_visibility, ball.confidence, sample.absence_reason) == (
        "out_of_frame",
        0.27,
        None,
    )
    assert (
        sample.pts,
        sample.annotation_pts,
        sample.annotation_time_seconds,
        sample.break_before,
    ) == (1001, None, 0.0, None)
    assert (sample.source_frame_index, sample.camera_id, sample.split) == (
        21,
        "cam2",
        "test",
    )
    assert camera.info is not None and camera.info.cameras[2].offset_sec == 2 / 3
    assert sample.events is not None
    assert [event.kind for event in sample.events] == ["bounce"]
    assert camera[1].events == ()
    assert camera.events is not None
    unrecorded, empty = camera.events.excluded_events
    assert unrecorded.reason == "Other court." and unrecorded.cameras_checked is None
    assert empty.cameras_checked == ()
