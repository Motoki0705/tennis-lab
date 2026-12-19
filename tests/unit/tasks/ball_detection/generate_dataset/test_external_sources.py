"""External releases -> independent datasets: frame alignment, recorded facts and refusals."""

from __future__ import annotations

import json
import shutil
from fractions import Fraction
from pathlib import Path

import pytest

from src.tasks.ball_detection.data.datasets.contracts import (
    BallYoloClip,
    BallYoloFrame,
    ExternalSource,
    TthqFrame,
    resize_by_endpoints,
)
from src.tasks.ball_detection.data.datasets.reader import BallDataset, CameraClip
from src.tasks.ball_detection.data.datasets.rows import check_frames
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
    stretches,
    table,
    text_lines,
)
from src.tasks.ball_detection.generate_dataset.sources.external.tta import _entries
from tests.support.tasks.ball_detection.external_sources import (
    SIZE,
    build_external,
    crlf,
    source_frames,
    write_release,
    yolo_line,
)


def _sources(clip: CameraClip) -> list[int]:
    return source_frames([float(clip[i].image.read_bgr().mean()) for i in range(len(clip))])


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
    ]
    clip = dataset.read_clip("latte_mv/match2/match2_5/000000-000004")
    assert _kinds(clip) == [("observed",), (), ("observed",), ("observed",)]
    assert [clip[i].annotated for i in range(4)] == [True, False, True, True]
    assert clip[2].balls[0].xy_native == (12.0, 22.0) and clip[2].balls[0].occluded is None
    assert clip.metadata.label_origin == "pseudo"  # type: ignore[union-attr]
    assert dataset.source is not None and dataset.source.label_origin == "pseudo"


def test_segments_merge_close_labels_and_pad_with_context() -> None:
    segments = Segments(context=2, merge_gap=4)
    found = stretches([10, 14, 30], 32, segments)
    assert [(s.start, s.stop, s.target_start, s.target_stop) for s in found] == [
        (8, 17, 10, 15),
        (28, 32, 30, 31),
    ]
    with pytest.raises(ValueError, match="twice the context"):
        Segments(context=3, merge_gap=4)
    with pytest.raises(ValueError, match="exceed"):
        stretches([32], 32, segments)


def _break_tta(root: Path, fault: str) -> dict[str, object]:
    if fault == "unconfigured video":
        (root / "videos" / "unlabelled.mp4").rename(root / "videos" / "stray.mp4")
    if fault == "unconfigured release json":
        # Labels of the unannotated video, beside the two read files.
        (root / "val.json").write_text(json.dumps([{"video": "unlabelled", "width": 64, "height": 48, "ball_pos": []}]))
    if fault in ("fractional frame", "boolean frame"):
        # int() would truncate both to frame 1 and label another image.
        entries = json.loads((root / "train.json").read_text())
        entries[1]["ball_pos"][0]["frame"] = 1.75 if fault == "fractional frame" else True
        (root / "train.json").write_text(json.dumps(entries))
    if fault == "conflicting duplicate":
        entries = json.loads((root / "test.json").read_text())
        entries[1]["ball_pos"][0]["ball_x"] = 21
        (root / "test.json").write_text(json.dumps(entries))
    if fault == "unknown visibility":
        entries = json.loads((root / "train.json").read_text())
        entries[0]["ball_pos"][0]["visibility"] = "V4"
        (root / "train.json").write_text(json.dumps(entries))
    return {}


def _break_tthq(root: Path, fault: str) -> dict[str, object]:
    if fault == "unknown event":
        (root / "annotations/01_cut_events.csv").write_bytes(crlf("#1", "frame;event", "3;Smash").encode())
    if fault == "wrong rate":
        return {"videos": {"01": {"youtube_id": "abcdefghijk", "fps": 25, "height": 48, "cut_start_s": 1}}}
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
    if fault == "colliding shift":
        # Label 3 would land on frame 3, already taken by shifted label 2.
        (root / "tennis/Labels/rally/rally_3.txt").write_text(yolo_line(5, 5) + "\n")
    if fault == "unused correction":
        return {"dropped_labels": {"rally": [[9, 9], [20, 21]]}}
    if fault == "unknown class":
        (root / "tennis/Labels/rally/rally_7.txt").write_text("1 0.5 0.5 0.1 0.1\n")
    if fault == "leading zero":
        # rally_07.txt and rally_7.txt would both be label 7.
        (root / "tennis/Labels/rally/rally_07.txt").write_text(yolo_line(5, 5) + "\n")
    if fault == "unconfigured subset":
        # A new subset beside the configured ones, in both trees.
        (root / "tableTennis/Videos/new").mkdir()
        (root / "tableTennis/Videos/new/clip.mp4").write_bytes(b"")
        (root / "tableTennis/Labels/new/clip").mkdir(parents=True)
    if fault == "folder and alias":
        # The correct name beside the configured misspelling: both would label "serve".
        (root / "tableTennis/Labels/set/serve").mkdir()
        (root / "tableTennis/Labels/set/serve/serve_3.txt").write_text(yolo_line(5, 5) + "\n")
    return {}


def _break_latte(root: Path, fault: str) -> dict[str, object]:
    if fault == "rally without ball":
        csv = root / "release_data/match1/match1_3/match1_3_ball.csv"
        csv.write_text("Frame,Visibility,X,Y\n0,0,0,0\n1,0,0,0\n2,0,0,0\n")
    if fault == "missing frame":
        csv = root / "release_data/match1/match1_3/match1_3_ball.csv"
        csv.write_text("Frame,Visibility,X,Y\n0,1,1,1\n2,1,1,1\n")
    rally = root / "release_data/match1/match1_3"
    if fault == "unconfigured video":
        shutil.copyfile(rally / "match1_3.mp4", rally / "match1_3_b.mp4")
    if fault == "unconfigured ball csv":
        shutil.copyfile(rally / "match1_3_ball.csv", rally / "match1_3_b_ball.csv")
    if fault == "spelled number":
        (rally / "match1_3_ball.csv").write_text("Frame,Visibility,X,Y\n0,1,+1,1\n1,1,1,1\n2,1,1,1\n")
    if fault == "extra column":
        # 0,1,10,20 with a stray field: DictReader would store (1, 10) and drop 20.
        (rally / "match1_3_ball.csv").write_text("Frame,Visibility,X,Y\n0,1,1,10,20\n1,1,1,1\n2,1,1,1\n")
    if fault == "unconfigured root entry":
        (root / "release_data_v2").mkdir()
    return {}


# (dataset, fault, breaker, the reason the build must give)
FAULTS = [
    ("tta", "unconfigured video", _break_tta, "unconfigured"),
    ("tta", "conflicting duplicate", _break_tta, "different labels"),
    ("tta", "unknown visibility", _break_tta, "unexpected point"),
    ("tta", "fractional frame", _break_tta, "expected an integer"),
    ("tta", "boolean frame", _break_tta, "expected an integer"),
    ("tta", "unconfigured release json", _break_tta, r"unconfigured \['val.json'\]"),
    ("tthq", "unknown event", _break_tthq, "unknown event"),
    ("tthq", "wrong rate", _break_tthq, "fps"),
    ("tthq", "repeated event", _break_tthq, "'Hit' twice"),
    ("tthq", "unconfigured video", _break_tthq, r"videos/: unconfigured \['03_zyxwvutsrqp.mp4'\]"),
    ("tthq", "unconfigured events", _break_tthq, r"annotations/: unconfigured \['03_cut_events.csv'\]"),
    ("tthq", "extra column", _break_tthq, "line 3: 3 fields, the header has 2"),
    ("tthq", "unconfigured root file", _break_tthq, r"unconfigured \['notes.txt'\]"),
    ("ball_yolo", "colliding shift", _break_ball_yolo, "land on frame"),
    ("ball_yolo", "unused correction", _break_ball_yolo, "covers no label"),
    ("ball_yolo", "unknown class", _break_ball_yolo, "of class 0, got '1 0.5"),
    ("ball_yolo", "leading zero", _break_ball_yolo, "rally_07.txt: expected a non-negative integer"),
    ("ball_yolo", "folder and alias", _break_ball_yolo, "both name serve"),
    (
        "ball_yolo",
        "unconfigured subset",
        _break_ball_yolo,
        r"unconfigured \['tableTennis/Labels/new', 'tableTennis/Videos/new'\]",
    ),
    ("latte_mv", "rally without ball", _break_latte, "without any detected ball"),
    ("latte_mv", "missing frame", _break_latte, "frames must be"),
    ("latte_mv", "unconfigured video", _break_latte, r"unexpected \['match1_3_b.mp4'\]"),
    ("latte_mv", "unconfigured ball csv", _break_latte, r"unexpected \['match1_3_b_ball.csv'\]"),
    ("latte_mv", "spelled number", _break_latte, "expected a non-negative integer, got '\\+1'"),
    ("latte_mv", "extra column", _break_latte, "line 2: 5 fields, the header has 4"),
    ("latte_mv", "unconfigured root entry", _break_latte, r"unconfigured \['release_data_v2'\]"),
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
        path.write_bytes(data)
        with pytest.raises(ValueError, match=reason):
            text_lines(path, "\n")
    path.write_bytes(b"#1\r\nframe;event\r\n3;Hit\r\n")
    assert text_lines(path, "\r\n") == ["#1", "frame;event", "3;Hit"]
    path.write_bytes(b"#1\nframe;event\n3;Hit\n")
    with pytest.raises(ValueError, match="ended by"):
        text_lines(path, "\r\n")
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


def test_tta_refuses_a_key_repeated_in_one_object(tmp_path: Path) -> None:
    point = '{"frame": 1, "ball_x": 1, "ball_y": 1, "visibility": "V1"}'
    entry = '[{"video": "a", "width": 64, "height": 48, "ball_pos": [%s]%s}]'
    path = tmp_path / "train.json"
    path.write_text(entry % (point, ""))
    assert set(_entries(path)) == {"a"}
    # json.loads would keep the last value of each repeated key without a word.
    for text, key in (
        (entry % (point, ', "ball_pos": []'), "ball_pos"),
        (entry % (point.replace('"frame": 1', '"frame": 1, "frame": 2'), ""), "frame"),
    ):
        path.write_text(text)
        with pytest.raises(ValueError, match=f"Duplicate JSON key '{key}'"):
            _entries(path)


def test_ball_yolo_label_files_are_read_as_written(tmp_path: Path) -> None:
    labels = tmp_path / "rally"
    labels.mkdir()
    (labels / "rally_7.txt").write_text(yolo_line(5, 5) + "\n")
    video = _Video("tennis", "tennis", "rally", (), labels)
    assert list(read_labels(video)) == [7]
    # Python's ``$`` also matches before a final newline; the whole name must match.
    (labels / "rally_7.txt\n").write_text(yolo_line(40, 30) + "\n")
    with pytest.raises(ValueError, match="Unexpected Ball-YOLO label entry"):
        read_labels(video)
    path = tmp_path / "box.txt"
    for line, reason in (
        ("0 0.5  0.5 0.1 0.1", "expected 'class cx cy w h'"),
        ("0 0.5 0.5 0.1 1e-3", "expected a number"),
        ("0 1.5 0.5 0.1 0.1", "leaves the normalized frame"),
        ("0 0.5 0.5 0.0 0.1", "leaves the normalized frame"),
    ):
        path.write_text(line + "\n")
        with pytest.raises(ValueError, match=reason):
            read_boxes(path)
    path.write_bytes(b"0 0.5 0.5 0.1 0.1\r\n")
    with pytest.raises(ValueError, match="stray line break"):
        read_boxes(path)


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

