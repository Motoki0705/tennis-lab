"""External releases -> independent datasets: frame alignment, recorded facts and refusals."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import shutil
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest
from pydantic import TypeAdapter

from src.tasks.ball_detection.data.datasets.contracts import (
    BallYoloClip,
    BallYoloFrame,
    BallYoloOutside,
    ExternalClip,
    ExternalFrame,
    ExternalSource,
    LabelShift,
    LatteMvFrame,
    TtaFrame,
    TthqClip,
    TthqFrame,
    YoloBox,
    resize_by_endpoints,
)
from src.tasks.ball_detection.data.datasets.external import (
    check_source,
    check_videos,
    stretches,
)
from src.tasks.ball_detection.data.datasets.reader import BallDataset, CameraClip
from src.tasks.ball_detection.data.datasets.rows import check_frames
from src.tasks.ball_detection.generate_dataset.generation import Source
from src.tasks.ball_detection.generate_dataset.sources.external import (
    ball_yolo,
    common,
    tta,
)
from src.tasks.ball_detection.generate_dataset.sources.external.ball_yolo import (
    _Video,
    read_boxes,
    read_labels,
)
from src.tasks.ball_detection.generate_dataset.sources.external.common import (
    Segments,
    check_tree,
    decimal_fraction,
    stored_size,
    table,
    text_lines,
)
from src.tasks.ball_detection.generate_dataset.sources.external.latte_mv import (
    read_ball_csv,
)
from src.tasks.ball_detection.generate_dataset.sources.external.tta import _entries
from tests.support.tasks.ball_detection.external_sources import (
    OUTSIDE,
    RECORDS,
    RELEASES,
    SIZE,
    build_external,
    crlf,
    seal_change,
    source_frames,
    tthq_row,
    write_release,
    yolo_line,
)


def _sources(clip: CameraClip) -> list[int]:
    frames: list[int] = source_frames([float(clip[i].image.read_bgr().mean()) for i in range(len(clip))])
    return frames


def _kinds(clip: CameraClip) -> list[tuple[str, ...]]:
    return [tuple(ball.kind for ball in clip[i].balls) for i in range(len(clip))]


def test_tta_visibility_codes_split_and_stored_frames(tmp_path: Path) -> None:
    dataset = build_external(tmp_path, "tta")
    # Clips follow the release file names ("train b" sorts before "train_a").
    assert [c.clip_id for c in dataset.clips] == [
        "tta/test_a/000003-000008",
        "tta/train_b/000000-000003",
        "tta/train_a/000000-000007",
    ]
    assert {c.clip_id: dataset.split_of(c.clip_id) for c in dataset.clips} == {
        "tta/test_a/000003-000008": "test",
        "tta/train_a/000000-000007": "train",
        "tta/train_b/000000-000003": "val",
    }
    clip = dataset.read_clip("tta/train_a/000000-000007")
    assert _sources(clip) == list(range(7))
    # Frame times are the video's own timestamps in its time base.
    assert [clip[i].pts * clip.time_base for i in range(7)] == [Fraction(i, 10) for i in range(7)]
    assert _kinds(clip) == [
        (), ("observed",), ("observed",), ("occlusion_estimated",), ("unresolved",), (), ()
    ]
    assert [clip[i].is_target for i in range(7)] == [False, True, True, True, True, False, False]
    assert [clip[i].balls[0].occluded for i in (1, 2, 3, 4)] == [False, True, True, None]
    assert clip[4].balls[0].xy_image is None and clip[1].balls[0].xy_image == (10.0, 12.0)
    # The duplicated test.json entry is one video with its frames once.
    test = dataset.read_clip("tta/test_a/000003-000008")
    assert _sources(test) == [3, 4, 5, 6, 7] and test[2].annotated
    assert dataset.source == ExternalSource(
        dataset="tta",
        origin="test release",
        original_root="racket/tta",
        label_origin="manual",
        segment_context=2,
        segment_merge_gap=4,
        max_height=48,
        excluded={"README.md": "dataset card", "videos/unlabelled.mp4": "no release JSON annotates it"},
        outside_clips=(),
    )
    renamed = dataset.read_clip("tta/train_b/000000-000003").metadata
    assert (renamed.recording_id, renamed.source_video) == ("train_b", "videos/train b.mp4")  # type: ignore[union-attr]
    metadata = clip.metadata
    assert (metadata.sport, metadata.source_video, metadata.release_file) == (  # type: ignore[union-attr]
        "table_tennis",
        "videos/train_a.MP4",
        "train.json",
    )
    BallDataset(tmp_path / "ball_detection/tta", "tta", expected_digest=dataset.digest).verify()


def test_taller_videos_are_downscaled_and_positions_map_endpoint_to_endpoint(tmp_path: Path) -> None:
    dataset = build_external(tmp_path, "tta", max_height=24)
    clip = dataset.read_clip("tta/train_a/000000-000007")
    assert clip.metadata.image_size == (32, 24) and clip.metadata.native_size == SIZE
    assert clip[1].image.read_bgr().shape == (24, 32, 3)
    assert clip[1].balls[0].xy_native == (10.0, 12.0)
    assert clip[1].balls[0].xy_image == (10 * 31 / 63, 12 * 23 / 47)
    # The last native pixel centre is the last stored one, never between it and the edge.
    assert clip[2].balls[0].xy_native == (63.0, 13.0) and clip[2].balls[0].xy_image == (31.0, 13 * 23 / 47)
    assert resize_by_endpoints((63.0, 47.0), SIZE, (32, 24)) == (31.0, 23.0)
    assert stored_size(1920, 1080, 720) == (1280, 720) and stored_size(640, 360, 720) == (640, 360)
    with pytest.raises(ValueError, match="exactly"):
        stored_size(1000, 1080, 720)


def test_tthq_cut_offset_events_and_flags(tmp_path: Path) -> None:
    dataset = build_external(tmp_path, "tthq")
    # Cut frame k is decoded frame 10 + k (the cut starts at 1 s of the 10 fps video).
    assert [c.clip_id for c in dataset.clips] == [
        "tthq/01/000010-000016",
        "tthq/01/000028-000033",
    ]
    clip = dataset.read_clip("tthq/01/000010-000016")
    assert _sources(clip) == list(range(10, 16))
    assert _kinds(clip) == [(), (), ("observed",), ("occlusion_estimated",), (), ()]
    assert [clip[i].event for i in range(6)] == [
        "unlabeled", "unlabeled", "none", "hit", "unlabeled", "unlabeled"
    ]
    assert [clip[i].break_before for i in range(6)] == [False, False, False, True, False, False]
    assert [clip[i].balls[0].reported_visibility for i in (2, 3)] == [2, 1]
    rows = clip.rows
    assert isinstance(rows[4], TthqFrame) and rows[4].ball_flag == 0 and rows[4].raw_x is None
    assert isinstance(rows[5], TthqFrame) and rows[5].source_events == ("Frontspin",)
    later = dataset.read_clip("tthq/01/000028-000033")
    assert later[2].event == "bounce" and later[2].break_before
    assert later.metadata.cut_first_frame == 10  # type: ignore[union-attr]
    assert dataset.source is not None
    assert dataset.source.excluded == {
        "annotations/204_cut_events.csv": "table keypoints only",
        "annotations/204_cut_keypoints.csv": "table keypoints only",
        "video_list.txt": "download list",
    }
    # An event and a row without a ball far from every ball stay in source.json.
    (outside,) = dataset.source.outside_clips
    assert (outside.source_video, outside.native_size) == ("videos/01_abcdefghijk.mp4", SIZE)
    assert [(r.frame_index, r.ball_flag, r.source_events, r.event) for r in outside.rows] == [  # type: ignore[union-attr]
        (24, None, ("End",), "unlabeled"),
        (36, 0, (), "unlabeled"),
    ]
    # Video frames with the video's own timestamps (10 fps).
    assert [row.pts * later.time_base for row in outside.rows] == [Fraction(24, 10), Fraction(36, 10)]


def test_ball_yolo_parts_corrections_and_unidentified_boxes(tmp_path: Path) -> None:
    dataset = build_external(tmp_path, "ball_yolo")
    assert [c.clip_id for c in dataset.clips] == [
        "ball_yolo/tennis/rally/part1/000000-000006",
        "ball_yolo/tennis/rally/part2/000000-000004",
        "ball_yolo/table_tennis_set/serve/000000-000004",
    ]
    first = dataset.read_clip("ball_yolo/tennis/rally/part1/000000-000006")
    # Labels 1 and 2 are shifted by one frame.
    assert _kinds(first) == [(), (), ("observed",), ("observed",), (), ()]
    assert first[2].balls[0].xy_native == pytest.approx((16.0, 12.0))
    # A one-pixel box touching the right edge is centred on the last pixel centre exactly.
    assert first[3].balls[0].xy_native is not None and first[3].balls[0].xy_native[0] == SIZE[0] - 1
    second = dataset.read_clip("ball_yolo/tennis/rally/part2/000000-000004")
    assert _sources(second) == [0, 1, 2, 3]
    # Label 7 is frame 1 of part 2; label 8 has two boxes and label 9 is dropped.
    assert _kinds(second) == [(), ("observed",), ("observed", "observed"), ()]
    assert [ball.track_id for ball in second[2].balls] == [None, None]
    assert second[1].balls[0].track_id == "ball"
    assert [second[i].is_target for i in range(4)] == [False, True, False, False]
    metadata = second.metadata
    assert isinstance(metadata, BallYoloClip)
    assert (metadata.part, metadata.part_frame_offset, metadata.sport) == (2, 6, "tennis")
    rows = second.rows
    # No label 6 exists (frame 0 states no box); label 9 is dropped.
    assert [row.label_index for row in rows if isinstance(row, BallYoloFrame)] == [None, 7, 8, None]
    assert dataset.source is not None and dataset.source.excluded == {
        "tableTennis/Labels/set/serv_original.csv": "CSV labels",
        "tableTennis/openTT": "not fetched",
        "tennis/Videos/README.MD": "notes",
    }
    # Two-box labels past the context of part 2, and the only label of part 3.
    outside = {record.source_video: record for record in dataset.source.outside_clips}
    third = outside["tennis/Videos/rally_(3).mp4"]
    assert isinstance(third, BallYoloOutside) and third.part_frame_offset == 12
    assert [(row.frame_index, row.label_index, len(row.boxes)) for row in third.rows] == [(1, 14, 2)]
    assert [row.label_index for row in outside["tennis/Videos/rally_(2).mp4"].rows] == [11]  # type: ignore[union-attr]
    serve = dataset.read_clip("ball_yolo/table_tennis_set/serve/000000-000004")
    assert serve.metadata.sport == "table_tennis" and _kinds(serve)[2] == ("observed",)
    assert dataset.split_of(serve.metadata.clip_id) == "test"
    # A label number on a frame the corrections do not map it to fails validation.
    wrong = tuple(
        row.model_copy(update={"label_index": 5}) if row.frame_index == 1 else row for row in rows
    )
    with pytest.raises(ValueError, match="corrections"):
        check_frames(metadata, wrong)
    # A centre past the last pixel centre is off the grid both training entries share.
    edge = first.rows[3]
    assert isinstance(edge, BallYoloFrame)
    beyond = edge.model_copy(update={"boxes": (edge.boxes[0].model_copy(update={"cx": 1.0}),)})
    with pytest.raises(ValueError, match="pixel-centre grid"):
        check_frames(first.metadata, tuple(beyond if row is edge else row for row in first.rows))


def test_latte_mv_pseudo_labels_keep_every_frame(tmp_path: Path) -> None:
    dataset = build_external(tmp_path, "latte_mv")
    assert [c.clip_id for c in dataset.clips] == [
        "latte_mv/match1/match1_3/000000-000003",
        "latte_mv/match2/match2_5/000000-000004",
        "latte_mv/match2/match2_6/000002-000005",
    ]
    clip = dataset.read_clip("latte_mv/match2/match2_5/000000-000004")
    assert _kinds(clip) == [("observed",), (), ("observed",), ("observed",)]
    assert [clip[i].annotated for i in range(4)] == [True, False, True, True]
    assert clip[2].balls[0].xy_native == (12.0, 22.0) and clip[2].balls[0].occluded is None
    assert clip.metadata.label_origin == "pseudo"  # type: ignore[union-attr]
    assert dataset.source is not None and dataset.source.label_origin == "pseudo"
    (outside,) = dataset.source.outside_clips
    assert [(row.frame_index, row.visibility) for row in outside.rows] == [(0, 0), (1, 0)]  # type: ignore[union-attr]


@pytest.mark.parametrize("name", ["tta", "tthq", "ball_yolo", "latte_mv"])
def test_every_release_record_is_in_a_clip_or_outside_them(tmp_path: Path, name: str) -> None:
    dataset = build_external(tmp_path, name)
    assert dataset.source is not None
    outside = {record.source_video: [row.frame_index for row in record.rows] for record in dataset.source.outside_clips}
    assert outside == OUTSIDE[name]
    # Each release record exactly once, with its values: a clip row turned empty is missed.
    found: dict[tuple[str, int], tuple[object, ...]] = {}
    for clip in dataset.clips:
        assert isinstance(clip, ExternalClip)
        held = range(clip.source_frame_start, clip.source_frame_start + clip.frame_count)
        assert not set(held) & set(outside.get(clip.source_video, []))
        for row in dataset.read_clip(clip.clip_id).rows:
            assert isinstance(row, ExternalFrame)
            if (value := _record(row)) is not None:
                key = (clip.source_video, clip.source_frame_start + row.frame_index)
                assert key not in found
                found[key] = value
    for record in dataset.source.outside_clips:
        for row in record.rows:
            value = _record(row)
            assert value is not None and (record.source_video, row.frame_index) not in found
            found[record.source_video, row.frame_index] = value
    assert found == RECORDS[name]


def _record(row: ExternalFrame) -> tuple[object, ...] | None:
    """The release values a row states (``RECORDS``), or ``None`` for a frame it does not."""
    if isinstance(row, TtaFrame):
        return None if row.visibility is None else (row.visibility, row.raw_x, row.raw_y)
    if isinstance(row, TthqFrame):
        if row.ball_flag is None and not row.source_events:
            return None
        return (row.ball_flag, row.raw_x, row.raw_y, row.source_events)
    if isinstance(row, BallYoloFrame):
        boxes = tuple((box.cx, box.cy, box.w, box.h) for box in row.boxes)
        return None if row.label_index is None else (row.label_index, boxes)
    assert isinstance(row, LatteMvFrame)
    return (row.visibility, row.raw_x, row.raw_y)


def test_outside_rows_are_checked_like_clip_rows(tmp_path: Path) -> None:
    dataset = build_external(tmp_path, "ball_yolo")
    source, clips = dataset.source, [clip for clip in dataset.clips if isinstance(clip, ExternalClip)]
    assert source is not None
    check_source(source, clips)
    second = next(r for r in source.outside_clips if r.source_video == "tennis/Videos/rally_(2).mp4")
    row = second.rows[0]
    assert isinstance(row, BallYoloFrame)
    off_grid = row.model_copy(update={"boxes": (row.boxes[0].model_copy(update={"cx": 1.0}), row.boxes[1])})
    third = next(r for r in source.outside_clips if r.source_video == "tennis/Videos/rally_(3).mp4")
    assert isinstance(third, BallYoloOutside) and third.label_shifts and third.dropped_labels == ((9, 9),)
    third_row = third.rows[0]
    for bad, reason in (
        (second.model_copy(update={"rows": (row.model_copy(update={"frame_index": 1}),)}), "of a clip"),
        (second.model_copy(update={"rows": (off_grid,)}), "pixel-centre grid"),
        (second.model_copy(update={"native_size": (32, 24)}), "disagree with its clips"),
        (second.model_copy(update={"part_frame_offset": 0}), "disagree with its clips"),
        (second.model_copy(update={"label_shifts": ()}), "disagree with its clips"),
        # Label 12 lands on frame 12, not on frame 5 of part 2 (frame 11).
        (second.model_copy(update={"rows": (row.model_copy(update={"label_index": 12}),)}), "does not belong"),
        # Part 3 has no clip: its own corrections place label 14, and must be the video's.
        (third.model_copy(update={"rows": (third_row.model_copy(update={"label_index": 15}),)}), "does not belong"),
        (third.model_copy(update={"dropped_labels": ((9, 10),)}), "record different corrections"),
        # A single box makes a clip, so it is no outside row; nor is a row without a label file.
        (second.model_copy(update={"rows": (row.model_copy(update={"boxes": row.boxes[:1]}),)}), "single ball"),
        (
            second.model_copy(update={"rows": (row.model_copy(update={"label_index": None, "boxes": ()}),)}),
            "states no release record",
        ),
        # Only a part of a recording with clips may lack clips of its own.
        (
            third.model_copy(update={"recording_id": "other", "source_video": "tennis/Videos/other.mp4"}),
            "outside rows of a video without clips",
        ),
    ):
        changed = tuple(bad if r.source_video == bad.source_video else r for r in source.outside_clips)
        if bad.source_video not in {r.source_video for r in source.outside_clips}:
            changed = (*source.outside_clips, bad)
        with pytest.raises(ValueError, match=reason):
            check_source(source.model_copy(update={"outside_clips": changed}), clips)
    document = source.model_dump(mode="json")
    document["outside_clips"][0]["dataset"] = "tta"
    with pytest.raises(ValueError):
        ExternalSource.model_validate(document)


def test_source_document_against_the_clip_headers(tmp_path: Path) -> None:
    dataset = build_external(tmp_path, "ball_yolo")
    source, clips = dataset.source, [clip for clip in dataset.clips if isinstance(clip, BallYoloClip)]
    assert source is not None
    part1, part2 = (next(c for c in clips if c.part == part) for part in (1, 2))
    outside2 = next(r for r in source.outside_clips if r.source_video == part2.source_video)

    def check(changed_clips: dict[str, BallYoloClip], *outside: BallYoloOutside, **changes: object) -> None:
        records = tuple(next((o for o in outside if o.source_video == r.source_video), r) for r in source.outside_clips)
        check_source(
            source.model_copy(update={"outside_clips": records, **changes}),
            [changed_clips.get(c.clip_id, c) for c in clips],
        )

    check({})
    reversed_shift = (LabelShift(first=2, last=1, shift=1),)
    assert isinstance(outside2, BallYoloOutside)
    for changed, outside, changes, reason in (
        ({}, (), {"excluded": {**source.excluded, part2.source_video: "excluded"}}, "Excluded release items are read"),
        ({part1.clip_id: part1.model_copy(update={"label_shifts": reversed_shift})}, (), {}, "runs backwards"),
        ({part1.clip_id: part1.model_copy(update={"part_frame_offset": 1})}, (), {}, "part 1 starts at offset 0"),
        # Part 1 holds frames 0..5 of the video, so part 2 cannot start at frame 4 (its
        # outside row left out: its label would no longer match its frame).
        (
            {part2.clip_id: part2.model_copy(update={"part_frame_offset": 4})},
            (),
            {"outside_clips": tuple(r for r in source.outside_clips if r is not outside2)},
            "part 1 holds frames past the offset of part 2",
        ),
        ({part2.clip_id: part2.model_copy(update={"part": 1})}, (), {}, "two videos are part 1"),
    ):
        with pytest.raises(ValueError, match=reason):
            check(changed, *outside, **changes)
    # Two clips of one TTHQ video: alike and apart, from the cut on.
    tthq = build_external(tmp_path, "tthq")
    tthq_source, tthq_clips = tthq.source, [clip for clip in tthq.clips if isinstance(clip, TthqClip)]
    assert tthq_source is not None and len(tthq_clips) == 2
    first, later = tthq_clips
    check_source(tthq_source, tthq_clips)
    for changed_clips, reason in (
        ([first, later.model_copy(update={"media_sha256": "0" * 64})], "its clips state different video facts"),
        ([first, later.model_copy(update={"source_frame_start": first.source_frame_start + 1})], "overlap"),
        # The cut starting at frame 30 would leave the End event of frame 24 before it.
        ([clip.model_copy(update={"cut_first_frame": 30}) for clip in tthq_clips], "before the first frame 30"),
    ):
        with pytest.raises(ValueError, match=reason):
            check_source(tthq_source, changed_clips)
    renamed = tthq_source.outside_clips[0].model_copy(update={"source_video": "videos/02_abcdefghijk.mp4"})
    with pytest.raises(ValueError, match="outside rows of a video without clips"):
        check_source(tthq_source.model_copy(update={"outside_clips": (renamed,)}), tthq_clips)
    # A clip row before the cut is refused with the clip.
    rows = tthq.read_clip(first.clip_id).rows
    with pytest.raises(ValueError, match="before the first frame 13 of the cut"):
        check_frames(first.model_copy(update={"cut_first_frame": 13}), rows)


def test_stored_documents_keep_the_release_constraints(tmp_path: Path) -> None:
    """What parsing the release refuses, the stored contracts refuse too."""
    # Ball-YOLO boxes have a positive size, as the label files must.
    for size in ({"w": 0.0}, {"h": 0.0}):
        with pytest.raises(ValueError, match="greater than 0"):
            YoloBox.model_validate({"class_id": 0, "cx": 0.5, "cy": 0.5, "w": 0.1, "h": 0.1, **size})
    dataset = build_external(tmp_path, "latte_mv")
    assert dataset.source is not None
    document = dataset.source.model_dump(mode="json")
    ExternalSource.model_validate(document)
    rows = document["outside_clips"][0]["rows"]
    assert [row["frame_index"] for row in rows] == [0, 1]

    def refused(change: Any, reason: str) -> None:
        changed = copy.deepcopy(document)
        change(changed)
        with pytest.raises(ValueError, match=reason):
            ExternalSource.model_validate(changed)

    def pts(doc: Any, value: int) -> None:
        doc["outside_clips"][0]["rows"][1]["pts"] = value

    refused(lambda doc: pts(doc, rows[0]["pts"]), "increasing PTS")
    refused(lambda doc: pts(doc, rows[0]["pts"] - 1), "increasing PTS")
    refused(lambda doc: doc["outside_clips"][0].update(native_size=[1, 48]), "two pixels per axis")
    refused(lambda doc: doc["excluded"].update({"./notes.txt": "notes"}), "normalized relative POSIX")
    refused(lambda doc: doc["excluded"].update({"notes.txt": " "}), "needs a reason")
    refused(lambda doc: doc.update(segment_merge_gap=3), "at least twice")


def test_release_files_are_hashed_from_the_bytes_parsed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    release, _ = write_release(tmp_path, "tta")
    original = (release / "train.json").read_bytes()
    probe = tta.probe_all

    def probe_then_edit(paths: list[Path], workers: int) -> object:
        # The release is corrected while the videos are probed, after train.json was read.
        timelines = probe(paths, workers)
        (release / "train.json").write_bytes(original.replace(b'"ball_x": 10', b'"ball_x": 11'))
        return timelines

    monkeypatch.setattr(tta, "probe_all", probe_then_edit)
    dataset = build_external(tmp_path, "tta")
    clip = dataset.read_clip("tta/train_a/000000-000007")
    assert clip.metadata.annotation_sha256 == hashlib.sha256(original).hexdigest()  # type: ignore[union-attr]
    assert clip[1].balls[0].xy_native == (10.0, 12.0)


def _empty_middle_part(tmp_path: Path) -> Path:
    """``rally`` without labels 7, 8 and 11: its part 2 holds no label, part 3 still label 14."""
    release: Path
    release, _ = write_release(tmp_path, "ball_yolo")
    for index in (7, 8, 11):
        (release / f"tennis/Labels/rally/rally_{index}.txt").unlink()
    return release


def test_a_part_without_labels_is_excluded_and_still_places_the_next(tmp_path: Path) -> None:
    _empty_middle_part(tmp_path)
    dataset = build_external(tmp_path, "ball_yolo")
    assert dataset.source is not None
    assert dataset.source.excluded["tennis/Videos/rally_(2).mp4"] == (
        "no label of rally falls on this part after the corrections"
    )
    third = next(r for r in dataset.source.outside_clips if r.source_video == "tennis/Videos/rally_(3).mp4")
    assert isinstance(third, BallYoloOutside) and third.part_frame_offset == 12
    assert [(row.frame_index, row.label_index) for row in third.rows] == [(1, 14)]  # type: ignore[union-attr]


def test_a_part_without_labels_changed_during_the_build_never_publishes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    release = _empty_middle_part(tmp_path)
    probe = ball_yolo.probe_all

    def probe_then_touch(paths: list[Path], workers: int) -> object:
        # Its length places part 3, yet it yields no clip that would be rechecked.
        timelines = probe(paths, workers)
        os.utime(release / "tennis/Videos/rally_(2).mp4", ns=(1, 1))
        return timelines

    monkeypatch.setattr(ball_yolo, "probe_all", probe_then_touch)
    with pytest.raises(ValueError, match=r"videos changed while the dataset was built: \[.*rally_\(2\)\.mp4"):
        build_external(tmp_path, "ball_yolo")
    assert not (tmp_path / "ball_detection" / "ball_yolo").exists()


def test_a_video_changed_during_the_build_never_publishes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    write_release(tmp_path, "tta")
    probe = tta.probe_all

    def probe_then_touch(paths: list[Path], workers: int) -> object:
        timelines = probe(paths, workers)
        os.utime(paths[0], ns=(1, 1))  # same bytes, another file version
        return timelines

    monkeypatch.setattr(tta, "probe_all", probe_then_touch)
    with pytest.raises(ValueError, match="videos changed while the dataset was built"):
        build_external(tmp_path, "tta")
    assert not (tmp_path / "ball_detection" / "tta").exists()


def test_segments_merge_close_labels_and_pad_with_context() -> None:
    segments = Segments(context=2, merge_gap=4)
    found = stretches([10, 14, 30], 32, segments.context, segments.merge_gap)
    assert [(s.start, s.stop, s.target_start, s.target_stop) for s in found] == [
        (8, 17, 10, 15),
        (28, 32, 30, 31),
    ]
    with pytest.raises(ValueError, match="twice the context"):
        Segments(context=3, merge_gap=4)
    with pytest.raises(ValueError, match="exceed"):
        stretches([32], 32, segments.context, segments.merge_gap)


def _unread(name: str, path: str) -> dict[str, object]:
    """The release's ``unread`` with ``path`` (inside a read directory) added."""
    return {"unread": {**RELEASES[name][1]()["unread"], path: "listed as unread"}}


def _break_tta(root: Path, fault: str) -> dict[str, object]:
    if fault == "unread annotated video":
        return _unread("tta", "videos/train_a.MP4")
    if fault == "unconfigured video":
        (root / "videos" / "unlabelled.mp4").rename(root / "videos" / "stray.mp4")
    if fault == "inexact integer":
        # R8-B3: the V0 point of train_a; 2**53 + 1 and 2**53 would store as one float.
        train = json.loads((root / "train.json").read_text())
        train[0]["ball_pos"][3]["ball_x"] = 2**53 + 1
        (root / "train.json").write_text(json.dumps(train))
    if fault == "unconfigured release json":
        # Labels of the unannotated video, beside the two read files.
        (root / "val.json").write_text(json.dumps([{"video": "unlabelled", "width": 64, "height": 48, "ball_pos": []}]))
    return {}


def _break_tthq(root: Path, fault: str) -> dict[str, object]:
    if fault == "centre without a ball":
        # R8-B4: cut frame 4 keeps a centre, but its flag says the ball is not annotated.
        keypoints = root / "annotations/01_cut_keypoints.csv"
        old_row, new_row = tthq_row(4, 0.0, 0.0, 0.0), tthq_row(4, 21.0, 15.0, 0.0)
        assert keypoints.read_text().count(old_row) == 1
        keypoints.write_bytes(keypoints.read_bytes().replace(old_row.encode(), new_row.encode()))
    if fault == "tiny centre without a ball":
        # R9-B2: a non-zero centre that a float would round to 0.0 on a row without a ball.
        keypoints = root / "annotations/01_cut_keypoints.csv"
        tiny = ";".join(["4", "0." + "0" * 323 + "1", "0.0", "0.0"] + ["0.0"] * 45)
        old_row = tthq_row(4, 0.0, 0.0, 0.0)
        keypoints.write_bytes(keypoints.read_bytes().replace(old_row.encode(), tiny.encode()))
    if fault == "unread used csv":
        return _unread("tthq", "annotations/01_cut_keypoints.csv")
    if fault == "unknown event":
        (root / "annotations/01_cut_events.csv").write_bytes(crlf("#1", "frame;event", "3;Smash").encode())
    if fault == "wrong rate":
        return {"videos": {"01": {"youtube_id": "abcdefghijk", "fps": 25, "width": 64, "height": 48, "cut_start_s": 1}}}
    if fault == "cropped video":
        # R9-B1: the positions were annotated in a wider frame than the video holds.
        return {"videos": {"01": {"youtube_id": "abcdefghijk", "fps": 10, "width": 72, "height": 48, "cut_start_s": 1}}}
    if fault == "repeated event":
        # The declared count matches the rows; only the repetition is wrong.
        (root / "annotations/01_cut_events.csv").write_bytes(crlf("#2", "frame;event", "3;Hit", "3;Hit").encode())
    # A download, or events without a keypoint file, used to pass unread.
    if fault == "unconfigured video":
        shutil.copyfile(root / "videos/01_abcdefghijk.mp4", root / "videos/03_zyxwvutsrqp.mp4")
    if fault == "unconfigured events":
        (root / "annotations/03_cut_events.csv").write_bytes(crlf("#0", "frame;event").encode())
    if fault == "extra column":
        # One field too many: DictReader would keep only 'Hit' under the header's names.
        (root / "annotations/01_cut_events.csv").write_bytes(crlf("#1", "frame;event", "3;Hit;Bounce").encode())
    if fault == "unconfigured root file":
        (root / "notes.txt").write_text("notes\n")
    return {}


def _break_ball_yolo(root: Path, fault: str) -> dict[str, object]:
    if fault == "unread label file":
        # The listing skips direct entries only: this single-box label would still be read.
        return _unread("ball_yolo", "tennis/Labels/rally/rally_7.txt")
    if fault == "unread label spelled ./":
        # The same file another way: it would be compared as an entry outside the subsets.
        return _unread("ball_yolo", "./tennis/Labels/rally/rally_7.txt")
    if fault == "colliding shift":
        # Label 3 would land on frame 3, already taken by shifted label 2.
        (root / "tennis/Labels/rally/rally_3.txt").write_text(yolo_line(5, 5) + "\n")
    if fault == "unused correction":
        return {"dropped_labels": {"rally": [[9, 9], [20, 21]]}}
    if fault == "leading zero":
        # rally_07.txt and rally_7.txt would both be label 7.
        (root / "tennis/Labels/rally/rally_07.txt").write_text(yolo_line(5, 5) + "\n")
    if fault == "unconfigured subset":
        # A new subset beside the configured ones, in both trees.
        (root / "tableTennis/Videos/new").mkdir()
        (root / "tableTennis/Videos/new/clip.mp4").write_bytes(b"")
        (root / "tableTennis/Labels/new/clip").mkdir(parents=True)
    if fault == "linked label":
        # R7-B3: label 7 points at a root file left unread, so the unread bytes would be read.
        label = root / "tennis/Labels/rally/rally_7.txt"
        label.rename(root / "parked.txt")
        label.symlink_to(root / "parked.txt")
        return _unread("ball_yolo", "parked.txt")
    if fault == "part zero":
        # R7-B11: an explicit part (0) is no unsplit video.
        videos = root / "tableTennis/Videos/set"
        (videos / "serve.avi").rename(videos / "serve_(0).avi")
    if fault == "lone part one":
        # R8-B2: a split recording has two or more parts.
        videos = root / "tableTennis/Videos/set"
        (videos / "serve.avi").rename(videos / "serve_(1).avi")
    if fault == "unsplit beside a part":
        videos = root / "tableTennis/Videos/set"
        shutil.copy(videos / "serve.avi", videos / "serve_(1).avi")
    if fault == "folder and alias":
        # The correct name beside the configured misspelling: both would label "serve".
        (root / "tableTennis/Labels/set/serve").mkdir()
        (root / "tableTennis/Labels/set/serve/serve_3.txt").write_text(yolo_line(5, 5) + "\n")
    return {}


def _break_latte(root: Path, fault: str) -> dict[str, object]:
    if fault == "unread ball csv":
        return _unread("latte_mv", "release_data/match1/match1_3/match1_3_ball.csv")
    if fault == "rally without ball":
        csv = root / "release_data/match1/match1_3/match1_3_ball.csv"
        csv.write_text("Frame,Visibility,X,Y\n0,0,0,0\n1,0,0,0\n2,0,0,0\n")
    rally = root / "release_data/match1/match1_3"
    if fault == "unconfigured video":
        shutil.copyfile(rally / "match1_3.mp4", rally / "match1_3_b.mp4")
    if fault == "unconfigured ball csv":
        shutil.copyfile(rally / "match1_3_ball.csv", rally / "match1_3_b_ball.csv")
    if fault == "unconfigured root entry":
        (root / "release_data_v2").mkdir()
    if fault == "empty match":
        # R9-B3: a match left empty by an incomplete extraction.
        (root / "release_data/match3").mkdir()
    if fault == "resized video":
        # R9-B1: the ball CSV positions were found in a 32x24 frame.
        return {"size": [32, 24]}
    return {}


# (dataset, fault, breaker, the reason the build must give)
FAULTS = [
    ("tta", "unconfigured video", _break_tta, "unconfigured"),
    ("tta", "unconfigured release json", _break_tta, r"unconfigured \['val.json'\]"),
    ("tta", "unread annotated video", _break_tta, r"unread entries read anyway \['videos/train_a.MP4'\]"),
    ("tta", "inexact integer", _break_tta, r"9007199254740993 has no exact float"),
    ("tthq", "centre without a ball", _break_tthq, r"frame 4: flag 0 marks no ball, but the centre is \(21.0, 15.0\)"),
    ("tthq", "unknown event", _break_tthq, "unknown event"),
    ("tthq", "wrong rate", _break_tthq, "fps"),
    ("tthq", "repeated event", _break_tthq, "'Hit' twice"),
    ("tthq", "unconfigured video", _break_tthq, r"videos/: unconfigured \['03_zyxwvutsrqp.mp4'\]"),
    ("tthq", "unconfigured events", _break_tthq, r"annotations/: unconfigured \['03_cut_events.csv'\]"),
    ("tthq", "extra column", _break_tthq, "line 3: 3 fields, the header has 2"),
    ("tthq", "unconfigured root file", _break_tthq, r"unconfigured \['notes.txt'\]"),
    ("tthq", "unread used csv", _break_tthq, r"read anyway \['annotations/01_cut_keypoints.csv'\]"),
    ("ball_yolo", "colliding shift", _break_ball_yolo, "land on frame"),
    ("ball_yolo", "unused correction", _break_ball_yolo, "covers no label"),
    ("ball_yolo", "leading zero", _break_ball_yolo, "rally_07.txt: expected a non-negative integer"),
    ("ball_yolo", "folder and alias", _break_ball_yolo, "both name serve"),
    ("ball_yolo", "unread label file", _break_ball_yolo, r"read anyway \['tennis/Labels/rally/rally_7.txt'\]"),
    ("ball_yolo", "linked label", _break_ball_yolo, r"symbolic links in the release \['tennis/Labels/rally/rally_7.txt'\]"),
    ("ball_yolo", "part zero", _break_ball_yolo, r"serve: parts must be \(1\)..\(n\) without gaps, n >= 2, got \[0\]"),
    ("ball_yolo", "lone part one", _break_ball_yolo, r"serve: parts must be \(1\)..\(n\) without gaps, n >= 2, got \[1\]"),
    ("ball_yolo", "unsplit beside a part", _break_ball_yolo, r"serve: an unsplit video and parts"),
    (
        "ball_yolo",
        "unread label spelled ./",
        _break_ball_yolo,
        r"unread: '\./tennis/Labels/rally/rally_7.txt' is not a normalized relative POSIX path",
    ),
    (
        "ball_yolo",
        "unconfigured subset",
        _break_ball_yolo,
        r"unconfigured \['tableTennis/Labels/new', 'tableTennis/Videos/new'\]",
    ),
    ("latte_mv", "rally without ball", _break_latte, "without any detected ball"),
    ("latte_mv", "unconfigured video", _break_latte, r"unexpected \['match1_3_b.mp4'\]"),
    ("latte_mv", "unconfigured ball csv", _break_latte, r"unexpected \['match1_3_b_ball.csv'\]"),
    ("latte_mv", "unconfigured root entry", _break_latte, r"unconfigured \['release_data_v2'\]"),
    ("latte_mv", "unread ball csv", _break_latte, r"read anyway \['release_data/match1/match1_3/match1_3_ball.csv'\]"),
    ("latte_mv", "empty match", _break_latte, r"LATTE-MV match match3 has no rally"),
    ("latte_mv", "resized video", _break_latte, r"not of the annotated size \(32, 24\): \['match1_3.mp4', 'match2_5.mp4', 'match2_6.mp4'\] \(3\)"),
    ("tthq", "tiny centre without a ball", _break_tthq, r"frame 4: 0\.0{323}1 has no float of the same decimal value"),
    ("tthq", "cropped video", _break_tthq, r"decoded 64x48 at 10 fps, the authors annotated 72x48 at 10 fps"),
]


@pytest.mark.parametrize(
    ("name", "fault", "breaker", "reason"), FAULTS, ids=[f"{n}-{f}" for n, f, _, _ in FAULTS]
)
def test_invalid_external_release_never_publishes(
    tmp_path: Path, name: str, fault: str, breaker: object, reason: str
) -> None:
    release, _ = write_release(tmp_path, name)
    changes = breaker(release, fault)  # type: ignore[operator]
    with pytest.raises(ValueError, match=reason):
        build_external(tmp_path, name, **changes)
    assert not (tmp_path / "ball_detection" / name).exists()


def test_release_text_is_read_as_written(tmp_path: Path) -> None:
    path = tmp_path / "release.csv"
    for data, reason in (
        (b"a;b\n\nc;d\n", "line 2: empty"),
        (b"a;b\r\nc;d\n", "line 1: empty or with a stray line break"),
        ("\ufeffa;b\n".encode(), "byte order mark"),
        (b"a;b\nc;d", "ended by"),
    ):
        with pytest.raises(ValueError, match=reason):
            text_lines(data, str(path), "\n")
    assert text_lines(b"#1\r\nframe;event\r\n3;Hit\r\n", "t", "\r\n") == ["#1", "frame;event", "3;Hit"]
    with pytest.raises(ValueError, match="ended by"):
        text_lines(b"#1\nframe;event\n3;Hit\n", "t", "\r\n")
    assert table(["frame;event", "3;Hit"], ";", ("frame", "event"), "t") == [{"frame": "3", "event": "Hit"}]
    for lines, reason in (
        (["frame;event", "3;Hit;Bounce"], "line 2: 3 fields"),
        (["frame;event", "3"], "line 2: 1 fields"),
        (["frame,event", "3,Hit"], "expected the header"),
    ):
        with pytest.raises(ValueError, match=reason):
            table(lines, ";", ("frame", "event"), "t")
    assert decimal_fraction("12.0", "x") == 12.0 and decimal_fraction("0.015625", "x") == 0.015625
    for text in ("12", "1e3", "nan", "+1.0", "01.0", "1.", ".5", " 1.0", "1_0.0"):
        with pytest.raises(ValueError, match="expected a number"):
            decimal_fraction(text, "x")
    # R9-B2: the float must keep the written value, so the bounds and the zero test hold.
    assert decimal_fraction("0.500000", "x") == 0.5 and decimal_fraction("1232.0", "x") == 1232.0
    for text, nearest in (
        ("1.0000000000000001", "1.0"),
        ("0." + "0" * 323 + "1", "0.0"),
        ("0.12345678901234567", "0.12345678901234566"),
    ):
        with pytest.raises(ValueError, match=rf"x: {text} has no float of the same decimal value \(nearest {nearest}\)"):
            decimal_fraction(text, "x")


def test_release_tree_accounts_for_every_entry(tmp_path: Path) -> None:
    for name in ("a/read/x", "a/notes.md", "README.md", "read2/y", "read2/skip.csv"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text("")
    read = ("a/read", "read2")
    # An unread file inside a read directory is left to the source that lists it.
    unread = {"a/notes.md": "notes", "README.md": "card", "read2/skip.csv": "beside the data"}
    check_tree(tmp_path, read, unread, absent=("a/gone",))
    (tmp_path / "a/stray").mkdir()
    with pytest.raises(ValueError, match=r"unconfigured \['a/stray'\]"):
        check_tree(tmp_path, read, unread)
    (tmp_path / "a/stray").rmdir()
    with pytest.raises(ValueError, match=r"missing \['b'\]"):
        check_tree(tmp_path, (*read, "b"), unread)
    with pytest.raises(ValueError, match=r"missing \['c.md'\]"):
        check_tree(tmp_path, read, {**unread, "c.md": "gone"})
    (tmp_path / "a/gone").mkdir()
    with pytest.raises(ValueError, match=r"present but not fetched \['a/gone'\]"):
        check_tree(tmp_path, read, unread, absent=("a/gone",))
    with pytest.raises(ValueError, match="not nested"):
        check_tree(tmp_path, ("a", "a/read"), {})
    # One entry, one spelling: another would be compared as a different entry.
    for spelled_read, spelled_unread, spelled_absent in (
        (("./a/read", "read2"), unread, ()),
        (("a/read/", "read2"), unread, ()),
        (read, {**unread, "./read2/skip.csv": "beside the data"}, ()),
        (read, {**unread, "read2/../README.md": "card"}, ()),
        (read, unread, ("a//gone",)),
    ):
        with pytest.raises(ValueError, match="is not a normalized relative POSIX path"):
            check_tree(tmp_path, spelled_read, spelled_unread, spelled_absent)
    # R7-B3: no entry is a link, inside read directories too, where the source lists.
    (tmp_path / "read2/y").unlink()
    (tmp_path / "read2/y").symlink_to(tmp_path / "README.md")
    with pytest.raises(ValueError, match=r"symbolic links in the release \['read2/y'\] \(1 in all\)"):
        check_tree(tmp_path, read, unread)
    (tmp_path / "read2/y").unlink()
    (tmp_path / "read2/y").write_text("")
    (tmp_path / "a/read/linked").symlink_to(tmp_path / "read2", target_is_directory=True)
    with pytest.raises(ValueError, match=r"symbolic links in the release \['a/read/linked'\]"):
        check_tree(tmp_path, read, unread)


def test_configured_release_paths_have_one_spelling_and_exclusions_a_reason() -> None:
    adapter: TypeAdapter[object] = TypeAdapter(Source)
    ball_yolo_settings = RELEASES["ball_yolo"][1]()
    subsets = copy.deepcopy(ball_yolo_settings["subsets"])
    subsets["tennis"]["videos"] = "./tennis/Videos"
    for name, changes, reason in (
        ("tta", {"root": "./racket/tta"}, r"root: '\./racket/tta'"),
        ("latte_mv", {"root": "racket//latte_mv"}, "root: 'racket//latte_mv'"),
        ("tthq", {"unread": {"video_list.txt/": "download list"}}, "unread: 'video_list.txt/'"),
        ("ball_yolo", {"subsets": subsets}, r"subset tennis videos: '\./tennis/Videos'"),
        ("ball_yolo", {"excluded_folders": {"tableTennis/../openTT": "not fetched"}}, "excluded_folders"),
        ("tthq", {"unread": {"video_list.txt": " "}}, "unread: 'video_list.txt' needs a reason"),
        ("tthq", {"excluded": {"204": ""}}, "excluded: '204' needs a reason"),
        ("ball_yolo", {"excluded_videos": {"serve": ""}}, "excluded_videos: 'serve' needs a reason"),
    ):
        with pytest.raises(ValueError, match=reason):
            adapter.validate_python({**RELEASES[name][1](), **changes})


def test_tta_refuses_a_key_repeated_in_one_object(tmp_path: Path) -> None:
    point = '{"frame": 1, "ball_x": 1, "ball_y": 1, "visibility": "V1"}'
    entry = '[{"video": "a", "width": 64, "height": 48, "ball_pos": [%s]%s}]'
    path = tmp_path / "train.json"
    assert set(_entries((entry % (point, "")).encode(), path)) == {"a"}
    # json.loads would keep the last value of each repeated key without a word.
    for text, key in (
        (entry % (point, ', "ball_pos": []'), "ball_pos"),
        (entry % (point.replace('"frame": 1', '"frame": 1, "frame": 2'), ""), "frame"),
    ):
        with pytest.raises(ValueError, match=f"Duplicate JSON key '{key}'"):
            _entries(text.encode(), path)


def _tta_document(*points: dict[str, object]) -> bytes:
    return json.dumps([{"video": "a", "width": 64, "height": 48, "ball_pos": [point]} for point in points]).encode()


def test_tta_checks_every_entry_before_merging_a_repeated_video(tmp_path: Path) -> None:
    path = tmp_path / "test.json"
    good = {"frame": 323, "ball_x": 296, "ball_y": 1, "visibility": "V1"}
    merged = _entries(_tta_document(good, good), path)["a"]
    assert merged.fields == {323: {"visibility": "V1", "raw_x": 296.0, "raw_y": 1.0}}
    # 323.0 == 323 and True == 1 in Python: a repeated entry must not hide either.
    for key, bad in (("frame", 323.0), ("ball_x", 296.0), ("ball_y", True)):
        wrong = {**good, key: bad}
        for order in ((wrong, good), (good, wrong)):
            with pytest.raises(ValueError, match="expected an integer"):
                _entries(_tta_document(*order), path)
    for point, reason in (
        ({**good, "ball_x": 297}, "different labels"),
        ({**good, "visibility": "V4"}, "unexpected point"),
        ({**good, "frame": 1.75}, "expected an integer"),
    ):
        with pytest.raises(ValueError, match=reason):
            _entries(_tta_document(good, point), path)


def test_latte_mv_ball_csv_is_read_as_written(tmp_path: Path) -> None:
    path = tmp_path / "r_ball.csv"
    assert read_ball_csv(b"Frame,Visibility,X,Y\n0,1,1,2\n1,0,0,0\n", path, 2) == {
        0: {"visibility": 1, "raw_x": 1, "raw_y": 2},
        1: {"visibility": 0, "raw_x": 0, "raw_y": 0},
    }
    for data, reason in (
        (b"Frame,Visibility,X,Y\n0,1,1,1\n2,1,1,1\n", "frames must be"),
        (b"Frame,Visibility,X,Y\n0,1,+1,1\n1,1,1,1\n", "expected a non-negative integer, got '\\+1'"),
        # 0,1,10,20 with a stray field: DictReader would store (1, 10) and drop 20.
        (b"Frame,Visibility,X,Y\n0,1,1,10,20\n1,1,1,1\n", "line 2: 5 fields, the header has 4"),
        (b"Frame,Visibility,X,Y\n0,2,1,1\n1,1,1,1\n", "visibility"),
    ):
        with pytest.raises(ValueError, match=reason):
            read_ball_csv(data, path, 2)
    assert isinstance(LatteMvFrame.model_validate({"frame_index": 0, "pts": 0, "is_target": False, "visibility": 0, "raw_x": 0, "raw_y": 0}), LatteMvFrame)


def test_ball_yolo_label_files_are_read_as_written(tmp_path: Path) -> None:
    labels = tmp_path / "rally"
    labels.mkdir()
    (labels / "rally_7.txt").write_text(yolo_line(5, 5) + "\n")
    video = _Video("tennis", "tennis", "rally", (), labels)
    boxes, digest = read_labels(video)
    assert list(boxes) == [7]
    data = (labels / "rally_7.txt").read_bytes()
    assert digest == hashlib.sha256(b"rally_7.txt\0" + data + b"\0").hexdigest()
    # Python's ``$`` also matches before a final newline; the whole name must match.
    (labels / "rally_7.txt\n").write_text(yolo_line(40, 30) + "\n")
    with pytest.raises(ValueError, match="Unexpected Ball-YOLO label entry"):
        read_labels(video)
    path = tmp_path / "box.txt"
    for line, reason in (
        ("0 0.5  0.5 0.1 0.1", "expected 'class cx cy w h'"),
        ("1 0.5 0.5 0.1 0.1", "of class 0, got '1 0.5"),
        ("0 0.5 0.5 0.1 1e-3", "expected a number"),
        ("0 1.5 0.5 0.1 0.1", "leaves the normalized frame"),
        ("0 0.5 0.5 0.0 0.1", "leaves the normalized frame"),
        # R9-B2: just above the frame width, which a float would round to 1.0.
        ("0 0.5 0.5 1.0000000000000001 0.1", "has no float of the same decimal value"),
    ):
        with pytest.raises(ValueError, match=reason):
            read_boxes((line + "\n").encode(), path)
    with pytest.raises(ValueError, match="stray line break"):
        read_boxes(b"0 0.5 0.5 0.1 0.1\r\n", path)


def test_shipped_external_configs_compose(tmp_path: Path) -> None:
    from hydra import compose, initialize_config_dir

    import src.utils.hydra  # noqa: F401  (registers the tennis_* resolvers)
    from src.tasks.ball_detection.generate_dataset.generation import Generation
    from src.utils.paths import PROJECT_ROOT

    configs = PROJECT_ROOT / "src" / "tasks" / "ball_detection" / "configs"
    with initialize_config_dir(config_dir=str(configs), version_base="1.3"):
        for name in ("tta", "tthq", "ball_yolo", "latte_mv"):
            raw = compose(
                "generate_dataset",
                overrides=[f"paths.data_root={tmp_path}/data", f"ball_source@source={name}"],
            )
            generation = Generation.from_config(raw)
            assert generation.destination.parts[-2:] == ("ball_detection", name)
            assert generation.path.parent.name in {"racket_sports_external", "ball_yolo"}



def _resealed(dataset: BallDataset, path: str, target: Path, change: Any) -> Path:
    """A copy of ``dataset`` whose JSON (lines) file ``path`` is changed and resealed, as a
    writer would have written it."""
    shutil.copytree(dataset.root, target)
    changed = target / path
    if path.endswith(".jsonl"):
        rows = [json.loads(line) for line in changed.read_text().splitlines()]
        change(rows)
        changed.write_text("".join(json.dumps(row) + "\n" for row in rows))
    else:
        document = json.loads(changed.read_text())
        change(document)
        changed.write_text(json.dumps(document))
    seal_change(target, changed)
    return target


def test_the_reader_refuses_sealed_documents_that_break_the_release_rules(tmp_path: Path) -> None:
    ball = build_external(tmp_path / "data", "ball_yolo")
    latte = build_external(tmp_path / "data", "latte_mv")

    def outside_row(document: Any, video: str) -> Any:
        return next(r for r in document["outside_clips"] if r["source_video"] == video)["rows"][0]

    part2 = "tennis/Videos/rally_(2).mp4"
    for dataset, change, reason in (
        # R6-B2: label 11 with one box would be a single ball left outside clips.
        (ball, lambda d: outside_row(d, part2).update(boxes=outside_row(d, part2)["boxes"][:1]), "single ball"),
        (ball, lambda d: outside_row(d, part2).update(label_index=None, boxes=[]), "states no release record"),
        # R6-B4: a box without width.
        (ball, lambda d: outside_row(d, part2)["boxes"][0].update(w=0.0), "greater than 0"),
        # R6-B3: frame 1 with the PTS of frame 0.
        (
            latte,
            lambda d: d["outside_clips"][0]["rows"][1].update(pts=d["outside_clips"][0]["rows"][0]["pts"]),
            "increasing PTS",
        ),
    ):
        root = _resealed(dataset, "source.json", tmp_path / f"case{len(list(tmp_path.iterdir()))}", change)
        with pytest.raises(ValueError, match=reason):
            BallDataset(root, dataset.dataset)
    # R6-B4 in a clip: the single box of label 7 without height.
    clip = next(c for c in ball.clips if c.clip_id == "ball_yolo/tennis/rally/part2/000000-000004")

    def flatten(rows: Any) -> None:
        rows[1]["boxes"][0]["h"] = 0.0

    root = _resealed(ball, clip.annotation, tmp_path / "flat", flatten)
    with pytest.raises(ValueError, match="greater than 0"):
        BallDataset(root, "ball_yolo").read_clip(clip.clip_id)
    # R7-B2: the undetected frame 1 written with visibility true would be a positive at (0, 0).
    undetected = next(c for c in latte.clips if c.clip_id == "latte_mv/match2/match2_5/000000-000004")

    def detected(rows: Any) -> None:
        assert rows[1]["visibility"] == 0
        rows[1]["visibility"] = True

    root = _resealed(latte, undetected.annotation, tmp_path / "boolean", detected)
    with pytest.raises(ValueError, match="expected an integer, got True"):
        BallDataset(root, "latte_mv").read_clip(undetected.clip_id)
    # R8-B3: a box width written as the integer 1 is no stored fraction (the writer stores 1.0).

    def whole(rows: Any) -> None:
        box = next(row for row in rows if row["boxes"])["boxes"][0]
        box["w"] = 1

    root = _resealed(ball, clip.annotation, tmp_path / "integer", whole)
    with pytest.raises(ValueError, match="expected a JSON fraction such as 764.0, got 1"):
        BallDataset(root, "ball_yolo").read_clip(clip.clip_id)


def _rows(dataset: BallDataset) -> tuple[list[ExternalClip], dict[str, tuple[ExternalFrame, ...]]]:
    clips: list[ExternalClip] = [clip for clip in dataset.clips if isinstance(clip, ExternalClip)]
    rows: dict[str, tuple[ExternalFrame, ...]] = {
        clip.clip_id: tuple(row for row in dataset.read_clip(clip.clip_id).rows if isinstance(row, ExternalFrame))
        for clip in clips
    }
    return clips, rows


def test_each_video_is_checked_as_the_generator_cut_it(tmp_path: Path) -> None:
    tthq = build_external(tmp_path, "tthq")
    assert tthq.source is not None
    tthq.check_videos()
    clips, rows = _rows(tthq)
    first = clips[0]

    def check(source: ExternalSource, changed: dict[str, tuple[ExternalFrame, ...]] | None = None) -> None:
        check_videos(source, clips, lambda clip: {**rows, **(changed or {})}[clip.clip_id])

    # Frame 12 has a ball and the video has a typed event: the release states no event there.
    index = next(i for i, row in enumerate(rows[first.clip_id]) if isinstance(row, TthqFrame) and row.event == "none")
    unlabeled = tuple(
        row.model_copy(update={"event": "unlabeled"}) if i == index else row for i, row in enumerate(rows[first.clip_id])
    )
    with pytest.raises(ValueError, match="the video's events make it 'none'"):
        check(tthq.source, {first.clip_id: unlabeled})
    # Other segments would have cut other clips: wider context, or one merged clip.
    for changes in ({"segment_context": 1}, {"segment_merge_gap": 40}):
        with pytest.raises(ValueError, match="are not the stretches"):
            check(tthq.source.model_copy(update=changes))
    # The End row outside clips with the PTS of frame 15, held by the first clip.
    end = tthq.source.outside_clips[0]
    early = end.model_copy(update={"rows": (end.rows[0].model_copy(update={"pts": rows[first.clip_id][5].pts}), *end.rows[1:])})
    with pytest.raises(ValueError, match="do not increase in PTS"):
        check(tthq.source.model_copy(update={"outside_clips": (early,)}))
    # LATTE-MV states every frame: an outside row left out is a lost record.
    latte = build_external(tmp_path, "latte_mv")
    assert latte.source is not None
    latte.check_videos()
    clips, rows = _rows(latte)
    lost = latte.source.outside_clips[0].model_copy(update={"rows": latte.source.outside_clips[0].rows[1:]})
    with pytest.raises(ValueError, match="rows are missing"):
        check(latte.source.model_copy(update={"outside_clips": (lost,)}))
    # A Ball-YOLO shift range covers one of the video's labels.
    ball = build_external(tmp_path, "ball_yolo")
    assert ball.source is not None
    ball.check_videos()
    clips, rows = _rows(ball)
    spare = (LabelShift(first=20, last=21, shift=0),)

    def unused(record: Any) -> Any:
        if isinstance(record, BallYoloClip | BallYoloOutside) and record.recording_id == "rally":
            return record.model_copy(update={"label_shifts": (*record.label_shifts, *spare)})
        return record

    with pytest.raises(ValueError, match=r"shift ranges \[\(20, 21\)\] cover no label"):
        check_videos(
            ball.source.model_copy(update={"outside_clips": tuple(map(unused, ball.source.outside_clips))}),
            [unused(clip) for clip in clips],
            lambda clip: rows[clip.clip_id],
        )


def test_a_generator_cutting_otherwise_never_publishes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cut = common.stretches

    def narrow(frames: list[int], frame_count: int, context: int, merge_gap: int) -> object:
        return cut(frames, frame_count, context - 1, merge_gap)

    monkeypatch.setattr(common, "stretches", narrow)
    with pytest.raises(ValueError, match="are not the stretches"):
        build_external(tmp_path, "tta")
    assert not (tmp_path / "ball_detection" / "tta").exists()


def test_clip_rows_keep_the_release_spelling(tmp_path: Path) -> None:
    """TTA writes whole-pixel JSON integers (also for V0) and a TTHQ frame lists its
    events once each, sorted, as the generator writes them."""
    tta_dataset = build_external(tmp_path, "tta")
    clip = tta_dataset.read_clip("tta/train_a/000000-000007")
    for index in (1, 4):  # V1 and V0
        row = clip.rows[index]
        assert isinstance(row, TtaFrame) and row.visibility is not None
        moved = tuple(r.model_copy(update={"raw_x": 10.5}) if r is row else r for r in clip.rows)
        with pytest.raises(ValueError, match="not whole pixels"):
            check_frames(clip.metadata, moved)
    tthq_dataset = build_external(tmp_path, "tthq")
    clip = tthq_dataset.read_clip("tthq/01/000010-000016")
    row = next(r for r in clip.rows if isinstance(r, TthqFrame) and r.source_events == ("Hit",))
    for events in (("Hit", "Frontspin"), ("Hit", "Hit")):
        changed = tuple(r.model_copy(update={"source_events": events}) if r is row else r for r in clip.rows)
        with pytest.raises(ValueError, match="once each, in sorted order"):
            check_frames(clip.metadata, changed)


def test_an_item_is_excluded_for_one_reason(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.tasks.ball_detection.generate_dataset.sources import external

    write_release(tmp_path, "tta")
    read = external.tta_videos

    def also_excluded(config: object, root: Path) -> object:
        release = read(config, root)  # type: ignore[arg-type]
        return release._replace(excluded={**release.excluded, "README.md": "excluded by the source"})

    monkeypatch.setattr(external, "tta_videos", also_excluded)
    with pytest.raises(ValueError, match=r"tta: excluded and unread \['README.md'\]"):
        build_external(tmp_path, "tta")
