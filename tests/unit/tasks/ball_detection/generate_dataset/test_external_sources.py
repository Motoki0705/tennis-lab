"""External release text, trees and settings: read as written and refused before any video.

Building datasets from encoded release videos is in
``tests/integration/tasks/ball_detection/generate_dataset/test_external_sources.py``.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import pytest
from pydantic import TypeAdapter

from src.tasks.ball_detection.data.datasets.contracts import LatteMvFrame
from src.tasks.ball_detection.data.datasets.external import stretches
from src.tasks.ball_detection.generate_dataset.generation import Source
from src.tasks.ball_detection.generate_dataset.sources.external.ball_yolo import (
    _Video,
    read_boxes,
    read_labels,
)
from src.tasks.ball_detection.generate_dataset.sources.external.common import (
    Segments,
    check_tree,
    decimal_fraction,
    table,
    text_lines,
)
from src.tasks.ball_detection.generate_dataset.sources.external.latte_mv import (
    read_ball_csv,
)
from src.tasks.ball_detection.generate_dataset.sources.external.tta import _entries
from tests.support.tasks.ball_detection.external_sources import RELEASES, yolo_line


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
