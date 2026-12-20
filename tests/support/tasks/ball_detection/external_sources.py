"""Tiny external releases (TTA, TTHQ, Ball-YOLO, LATTE-MV) in their original layouts.

Every video frame is a uniform gray of ``frame_value(index)``, so a stored JPEG
identifies the source frame it was decoded from. Each release has a ball on the
last pixel centre of a train clip (``EDGES``), and the writers take the native
frame size so the same releases can be stored downscaled. TTHQ, Ball-YOLO and
LATTE-MV also state frames that no clip holds (``OUTSIDE``); ``RECORDS`` lists
every record each release states.
"""

from __future__ import annotations

import hashlib
import json
from fractions import Fraction
from pathlib import Path
from typing import Any

import av
import numpy as np
from pydantic import TypeAdapter

from src.tasks.ball_detection.data.datasets.reader import BallDataset
from src.tasks.ball_detection.generate_dataset.generation import Generation, Source
from src.tasks.base.annotation.media import encode_video

SIZE = (64, 48)  # width, height
Size = tuple[int, int]
TIME_BASE = Fraction(1, 1000)
PTS_STEP = 100  # 10 fps
SEGMENTS = {"context": 2, "merge_gap": 4}
COMMON = {"segments": SEGMENTS, "max_height": 48, "workers": 2, "origin": "test release"}


def frame_value(index: int) -> int:
    return 8 + 4 * index


def source_frames(gray_levels: list[float]) -> list[int]:
    """Source frame index of each decoded gray level (YUV round trips shift levels by about 1)."""
    indices = [round((level - 8) / 4) for level in gray_levels]
    for level, index in zip(gray_levels, indices, strict=True):
        if abs(level - frame_value(index)) > 1.5:
            raise AssertionError(f"Gray level {level} identifies no source frame")
    return indices


def write_video(path: Path, frames: int, *, size: Size = SIZE) -> None:
    """A ``frames``-frame 10 fps video whose frame ``i`` is gray ``frame_value(i)``."""
    width, height = size
    path.parent.mkdir(parents=True, exist_ok=True)
    encode_video(
        path,
        width=width,
        height=height,
        time_base=TIME_BASE,
        rate=Fraction(1, TIME_BASE * PTS_STEP),
        frames=[
            (
                av.VideoFrame.from_ndarray(
                    np.full((height, width, 3), frame_value(i), dtype=np.uint8), format="rgb24"
                ),
                i * PTS_STEP,
                PTS_STEP,
            )
            for i in range(frames)
        ],
        crf=0,
        preset="ultrafast",
        keyframe_pts=frozenset(i * PTS_STEP for i in range(0, frames, 4)),
    )


TTHQ_HEADER = (
    "frame;ball center_x;ball center_y;ball center_flag;blur min_x;blur min_y;blur min_flag;"
    "blur max_x;blur max_y;blur max_flag;"
    + ";".join(f"{point:02d}_{axis}" for point in range(1, 14) for axis in ("x", "y", "flag"))
)


def tthq_row(frame: int, x: float, y: float, flag: float) -> str:
    return ";".join([str(frame), str(x), str(y), str(flag)] + ["0.0"] * 45)


def crlf(*lines: str) -> str:
    """TTHQ's CSVs end every line with ``\\r\\n``."""
    return "".join(f"{line}\r\n" for line in lines)


def write_tthq(root: Path, size: Size = SIZE) -> None:
    """Video ``01`` (40 frames, cut from 1 s = frame 10) and table-only ``204``;
    cut frame 2 has a ball on the last pixel centre. Cut frame 14 (an ``End``) and
    26 (a row without a ball) are further than the context from every ball."""
    annotations = root / "annotations"
    annotations.mkdir(parents=True)
    rows = [
        tthq_row(2, float(size[0] - 1), 12.0, 2.0),
        tthq_row(3, 20.0, 14.0, 1.0),
        tthq_row(4, 0.0, 0.0, 0.0),
        tthq_row(20, 30.0, 16.0, 2.0),
        tthq_row(26, 0.0, 0.0, 0.0),
    ]
    (annotations / "01_cut_keypoints.csv").write_bytes(crlf("#30", TTHQ_HEADER, *rows).encode())
    # As in the release: '#<cut frames>' for keypoints, '#<event rows>' for events.
    (annotations / "01_cut_events.csv").write_bytes(
        crlf("#4", "frame;event", "3;Hit", "5;Frontspin", "14;End", "20;Bounce").encode()
    )
    (annotations / "204_cut_keypoints.csv").write_bytes(
        crlf("#5", TTHQ_HEADER, tthq_row(1, 0.0, 0.0, 0.0)).encode()
    )
    (annotations / "204_cut_events.csv").write_bytes(crlf("#0", "frame;event").encode())
    (root / "video_list.txt").write_text("01 https://www.youtube.com/watch?v=abcdefghijk\n")
    write_video(root / "videos" / "01_abcdefghijk.mp4", 40, size=size)


def tthq_config(size: Size = SIZE) -> dict[str, Any]:
    return {
        "dataset": "tthq",
        "root": "racket/tthq",
        "videos": {"01": {"youtube_id": "abcdefghijk", "fps": 10, "width": size[0], "height": size[1], "cut_start_s": 1}},
        "excluded": {"204": "table keypoints only"},
        "unread": {"video_list.txt": "download list"},
        "split": {"train": ["01"], "val": [], "test": []},
        **COMMON,
    }


def tta_entry(video: str, points: list[tuple[int, int, int, str]], size: Size = SIZE) -> dict[str, object]:
    return {
        "video": video,
        "width": size[0],
        "height": size[1],
        "ball_pos": [
            {"frame": f, "ball_x": x, "ball_y": y, "visibility": v} for f, x, y, v in points
        ],
    }


def write_tta(root: Path, size: Size = SIZE) -> None:
    """``train_a`` (an ``.MP4`` file; frame 2 on the last pixel centre) and ``train b``
    (a space, as in one release name) in train.json, ``test_a.mp4`` twice in test.json,
    one unannotated video, and a dataset card."""
    edge = size[0] - 1
    train = [
        tta_entry(
            "train_a",
            [(1, 10, 12, "V1"), (2, edge, 13, "V2"), (3, 12, 14, "V3"), (4, 0, 0, "V0")],
            size,
        ),
        {**tta_entry("train b", [(0, 5, 5, "V1")], size), "id": 2},
    ]
    test_entry = {**tta_entry("test_a.mp4", [(5, 20, 20, "V1")], size), "id": 7}
    root.mkdir(parents=True)
    (root / "train.json").write_text(json.dumps(train))
    (root / "test.json").write_text(json.dumps([test_entry, test_entry]))
    (root / "README.md").write_text("# TTA\n")
    for name, frames in (
        ("train_a.MP4", 8),
        ("train b.mp4", 3),
        ("test_a.mp4", 10),
        ("unlabelled.mp4", 2),
    ):
        write_video(root / "videos" / name, frames, size=size)


def tta_config(size: Size = SIZE) -> dict[str, Any]:
    return {
        "dataset": "tta",
        "root": "racket/tta",
        "val_videos": ["train b"],
        "unannotated_videos": ["unlabelled"],
        "unread": {"README.md": "dataset card"},
        **COMMON,
    }


def write_latte(root: Path, size: Size = SIZE) -> None:
    """Two matches; rally ``match2_5`` has an undetected frame, frame 1 of
    ``match1_3`` is on the last pixel centre and the first two frames of
    ``match2_6`` are undetected further than the context from its ball. Each rally
    keeps a release companion and ``match2_5`` a macOS ``.DS_Store``."""
    for match, rally, visible in (
        ("match1", "match1_3", [1, 1, 1]),
        ("match2", "match2_5", [1, 0, 1, 1]),
        ("match2", "match2_6", [0, 0, 0, 0, 1]),
    ):
        directory = root / "release_data" / match / rally
        write_video(directory / f"{rally}.mp4", len(visible), size=size)
        rows = [
            f"{i},{v},{10 + i if v else 0},{20 + i if v else 0}" for i, v in enumerate(visible)
        ]
        if rally == "match1_3":
            rows[1] = f"1,1,{size[0] - 1},21"
        (directory / f"{rally}_ball.csv").write_text(
            "Frame,Visibility,X,Y\n" + "\n".join(rows) + "\n"
        )
        (directory / f"{rally}_metadata.json").write_text("{}\n")
    (root / "release_data" / "match2" / "match2_5" / ".DS_Store").write_bytes(b"\0")


def latte_config(size: Size = SIZE) -> dict[str, Any]:
    return {
        "dataset": "latte_mv",
        "root": "racket/latte_mv",
        "split": {"val_ratio": 0.0, "test_ratio": 0.0, "seed": 0},
        "size": list(size),
        "unread": {},
        **COMMON,
    }


def yolo_box(x: float, y: float, *, width: float = 0.05, size: Size = SIZE) -> tuple[float, float, float, float]:
    """``cx, cy, w, h`` of a box centred on pixel ``(x, y)``: YOLO centres are continuous,
    pixel ``i`` spans ``[i, i + 1]``, so its centre is ``(i + 0.5) / size``."""
    return ((x + 0.5) / size[0], (y + 0.5) / size[1], width, 0.06)


def yolo_line(x: float, y: float, *, width: float = 0.05, size: Size = SIZE) -> str:
    """The label-file line of ``yolo_box`` (each number written exactly)."""
    return "0 " + " ".join(repr(value) for value in yolo_box(x, y, width=width, size=size))


# The two boxes of labels 8, 11 and 14: neither square nor alike, so a swapped value shows.
TWO_BOXES = ((8, 6, 0.05), (40, 30, 0.08))


def write_ball_yolo(root: Path, size: Size = SIZE) -> None:
    """Tennis ``rally`` split into two 6-frame parts; table tennis ``serve`` whose label
    folder is misspelled ``serv`` (its files still carry the video's name).

    ``rally`` labels: 1, 2 (shifted by +1 to frames 2, 3; label 2 is a one-pixel box
    touching the right edge, centred on the last pixel), 7 (frame 1 of part 2),
    8 (two boxes), 9 (dropped), 11 (two boxes, past the context of part 2) and 14
    (two boxes, shifted by -1 to frame 1 of part 3, which has no single-box label).
    """
    tennis_videos, tennis_labels = root / "tennis" / "Videos", root / "tennis" / "Labels"
    for part in (1, 2, 3):
        write_video(tennis_videos / f"rally_({part}).mp4", 6, size=size)
    (tennis_videos / "README.MD").write_text("sources\n")
    labels = tennis_labels / "rally"
    labels.mkdir(parents=True)
    for index, x in ((1, 16), (7, 32), (9, 4)):
        (labels / f"rally_{index}.txt").write_text(yolo_line(x, 12, size=size) + "\n")
    edge = yolo_line(size[0] - 1, 12, width=1 / size[0], size=size)
    (labels / "rally_2.txt").write_text(edge + "\n")
    for index in (8, 11, 14):
        (labels / f"rally_{index}.txt").write_text(
            "".join(yolo_line(x, y, width=width, size=size) + "\n" for x, y, width in TWO_BOXES)
        )
    tt_videos, tt_labels = (
        root / "tableTennis" / "Videos" / "set",
        root / "tableTennis" / "Labels" / "set",
    )
    write_video(tt_videos / "serve.avi", 4, size=size)
    (tt_labels / "serv").mkdir(parents=True)
    (tt_labels / "serv" / "serve_2.txt").write_text(yolo_line(20, 20, size=size) + "\n")
    (tt_labels / "serv_original.csv").write_text("Frame,Visibility,X,Y\n")


def ball_yolo_config(size: Size = SIZE) -> dict[str, Any]:
    return {
        "dataset": "ball_yolo",
        "root": "racket/ball_yolo",
        "subsets": {
            "tennis": {"sport": "tennis", "videos": "tennis/Videos", "labels": "tennis/Labels"},
            "table_tennis_set": {
                "sport": "table_tennis",
                "videos": "tableTennis/Videos/set",
                "labels": "tableTennis/Labels/set",
            },
        },
        "excluded_folders": {"tableTennis/openTT": "not fetched"},
        "unread": {
            "tennis/Videos/README.MD": "notes",
            "tableTennis/Labels/set/serv_original.csv": "CSV labels",
        },
        "label_aliases": {"serv": "serve"},
        "excluded_videos": {},
        "label_shifts": {"rally": [[1, 2, 1], [14, 14, -1]]},
        "dropped_labels": {"rally": [[9, 9]]},
        "split": {"train": ["rally"], "val": [], "test": ["serve"]},
        **COMMON,
    }


RELEASES = {
    "tta": (write_tta, tta_config),
    "tthq": (write_tthq, tthq_config),
    "ball_yolo": (write_ball_yolo, ball_yolo_config),
    "latte_mv": (write_latte, latte_config),
}
# Video and decoded frames of the rows that no clip holds.
OUTSIDE = {
    "tta": {},
    "tthq": {"videos/01_abcdefghijk.mp4": [24, 36]},
    "ball_yolo": {"tennis/Videos/rally_(2).mp4": [5], "tennis/Videos/rally_(3).mp4": [1]},
    "latte_mv": {"release_data/match2/match2_6/match2_6.mp4": [0, 1]},
}
# Every record of each release at ``SIZE``, by video and decoded frame: TTA (visibility,
# x, y), TTHQ (ball flag, x, y, event names), Ball-YOLO (label number, each box's
# cx, cy, w, h) and LATTE-MV (visibility, x, y). A dataset holds each in a clip row or ``outside_clips``;
# what else the releases hold is excluded: TTA's unannotated video, TTHQ's table-only
# ``204`` and Ball-YOLO's dropped label 9.
RECORDS: dict[str, dict[tuple[str, int], tuple[object, ...]]] = {
    "tta": {
        ("videos/train_a.MP4", 1): ("V1", 10.0, 12.0),
        ("videos/train_a.MP4", 2): ("V2", 63.0, 13.0),
        ("videos/train_a.MP4", 3): ("V3", 12.0, 14.0),
        ("videos/train_a.MP4", 4): ("V0", 0.0, 0.0),
        ("videos/train b.mp4", 0): ("V1", 5.0, 5.0),
        ("videos/test_a.mp4", 5): ("V1", 20.0, 20.0),
    },
    # Cut frame ``c`` is decoded frame ``10 + c``.
    "tthq": {
        ("videos/01_abcdefghijk.mp4", 12): (2, 63.0, 12.0, ()),
        ("videos/01_abcdefghijk.mp4", 13): (1, 20.0, 14.0, ("Hit",)),
        ("videos/01_abcdefghijk.mp4", 14): (0, None, None, ()),
        ("videos/01_abcdefghijk.mp4", 15): (None, None, None, ("Frontspin",)),
        ("videos/01_abcdefghijk.mp4", 24): (None, None, None, ("End",)),
        ("videos/01_abcdefghijk.mp4", 30): (2, 30.0, 16.0, ("Bounce",)),
        ("videos/01_abcdefghijk.mp4", 36): (0, None, None, ()),
    },
    # Parts of ``rally`` start at video frames 0, 6 and 12; labels 1 and 2 are shifted by +1
    # and label 14, outside clips, by -1.
    "ball_yolo": {
        ("tennis/Videos/rally_(1).mp4", 2): (1, (yolo_box(16, 12),)),
        ("tennis/Videos/rally_(1).mp4", 3): (2, (yolo_box(SIZE[0] - 1, 12, width=1 / SIZE[0]),)),
        ("tennis/Videos/rally_(2).mp4", 1): (7, (yolo_box(32, 12),)),
        ("tennis/Videos/rally_(2).mp4", 2): (8, tuple(yolo_box(x, y, width=w) for x, y, w in TWO_BOXES)),
        ("tennis/Videos/rally_(2).mp4", 5): (11, tuple(yolo_box(x, y, width=w) for x, y, w in TWO_BOXES)),
        ("tennis/Videos/rally_(3).mp4", 1): (14, tuple(yolo_box(x, y, width=w) for x, y, w in TWO_BOXES)),
        ("tableTennis/Videos/set/serve.avi", 2): (2, (yolo_box(20, 20),)),
    },
    "latte_mv": {
        **{
            ("release_data/match1/match1_3/match1_3.mp4", i): row
            for i, row in enumerate([(1, 10, 20), (1, 63, 21), (1, 12, 22)])
        },
        **{
            ("release_data/match2/match2_5/match2_5.mp4", i): row
            for i, row in enumerate([(1, 10, 20), (0, 0, 0), (1, 12, 22), (1, 13, 23)])
        },
        **{
            ("release_data/match2/match2_6/match2_6.mp4", i): row
            for i, row in enumerate([(0, 0, 0), (0, 0, 0), (0, 0, 0), (0, 0, 0), (1, 14, 24)])
        },
    },
}
# Train clip and frame of each release's ball on the last pixel centre (x = W - 1).
EDGES = {
    "tta": ("tta/train_a/000000-000007", 2),
    "tthq": ("tthq/01/000010-000016", 2),
    "ball_yolo": ("ball_yolo/tennis/rally/part1/000000-000006", 3),
    "latte_mv": ("latte_mv/match1/match1_3/000000-000003", 1),
}


def write_release(data_root: Path, name: str, size: Size = SIZE) -> tuple[Path, dict[str, Any]]:
    """Write the tiny release of ``name`` (``size`` frames); return its root and config."""
    write, config = RELEASES[name]
    settings = config(size)
    release = data_root / settings["root"]
    write(release, size)
    return release, settings


def build_external(data_root: Path, name: str, *, size: Size = SIZE, **changes: Any) -> BallDataset:
    """Write the tiny release of ``name`` below ``data_root`` (if absent) and generate its dataset."""
    write, config = RELEASES[name]
    settings = config(size)
    release = data_root / settings["root"]
    if not release.exists():
        write(release, size)
    source = TypeAdapter(Source).validate_python({**settings, **changes})
    destination = data_root / "ball_detection" / name
    destination.parent.mkdir(parents=True, exist_ok=True)
    dataset: BallDataset = Generation(source, release, destination).build()
    return dataset


def seal_change(root: Path, changed: Path) -> None:
    """Record a changed file of the dataset at ``root`` in its hash list, as a writer
    would have: the reader then judges the content, not a hash mismatch."""
    path = root / "hashes.json"
    manifest = json.loads(path.read_bytes())
    for entry in manifest["files"]:
        if entry[0] == changed.relative_to(root).as_posix():
            entry[1:] = [changed.stat().st_size, hashlib.sha256(changed.read_bytes()).hexdigest()]
    manifest["digest"] = hashlib.sha256(json.dumps(manifest["files"], separators=(",", ":")).encode()).hexdigest()
    path.write_text(json.dumps(manifest))
