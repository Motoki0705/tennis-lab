"""TTHQ (Uplifting Table Tennis) cut annotations and YouTube videos -> the ``tthq`` dataset.

Layout below ``root``: ``annotations/<NN>_cut_keypoints.csv`` and
``<NN>_cut_events.csv`` from the authors' release, and
``videos/<NN>_<youtube_id>.mp4`` downloaded in the format the authors list.
The authors annotated their own ffmpeg cut (``-ss cut_start_s``, re-encoded),
so annotation frame ``k`` is decoded frame ``i0 + k`` of the download, where
``i0`` is the first frame at or after ``cut_start_s``. The keypoint file starts
with ``#<frames of the cut>`` and has rows only for annotated frames; the event
file starts with ``#<event rows>``. ``annotations/`` holds exactly the two files
of every configured or excluded name, ``videos/`` exactly the configured
downloads, and ``root`` nothing else but its ``unread`` entries; any other file
stops the build. The CSVs are read as the authors wrote them: ``\r\n`` line
ends, no empty line, ``;`` between exactly the header's fields, coordinates
like ``123.0``. A frame names an event once. Each CSV is read once and hashed
from the bytes that were parsed.

Each frame keeps the ball flag and centre of its keypoint row and the event
names of its frame. A row with flag ``0`` (no ball) records the centre
``(0.0, 0.0)``; any other centre contradicts the flag and stops the build. ``event`` is ``hit``/``bounce`` for ``Hit``/``Bounce``; in
a video with any typed event, the other frames with a ball are ``none``;
everything else is ``unlabeled``. Blur endpoints and the 13 table keypoints
stay in the original CSV.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any, Literal

from src.tasks.ball_detection.data.datasets.contracts import (
    Split,
    TthqFrame,
)
from src.tasks.ball_detection.data.datasets.external import (
    TTHQ_EVENTS,
    TTHQ_TYPED_EVENTS,
)
from src.tasks.base.annotation.contracts import Document, PositiveInt
from src.tasks.base.annotation.media import Timeline

from .common import (
    Output,
    Release,
    VideoLabels,
    bytes_sha256,
    check_skipped,
    check_tree,
    decimal,
    decimal_fraction,
    media_versions,
    probe_all,
    read_release,
    reasons,
    sha256,
    table,
    text_lines,
)

_BALL_COLUMNS = ("frame", "ball center_x", "ball center_y", "ball center_flag")
_BLUR_COLUMNS = tuple(f"blur {end}_{axis}" for end in ("min", "max") for axis in ("x", "y", "flag"))
_TABLE_COLUMNS = tuple(f"{point:02d}_{axis}" for point in range(1, 14) for axis in ("x", "y", "flag"))
KEYPOINT_COLUMNS = _BALL_COLUMNS + _BLUR_COLUMNS + _TABLE_COLUMNS
_FLAGS = {"0.0": 0, "1.0": 1, "2.0": 2}


class TthqVideo(Document):
    youtube_id: str
    fps: PositiveInt
    # The frame size the authors annotated in; the decoded video must have it.
    width: PositiveInt
    height: PositiveInt
    cut_start_s: int


class Tthq(Output):
    dataset: Literal["tthq"]
    videos: dict[str, TthqVideo]
    # Annotation files that deliberately yield no clips, with the reason.
    excluded: dict[str, str]
    split: dict[Split, list[str]]

    def model_post_init(self, __context: Any) -> None:
        super().model_post_init(__context)
        reasons(self.excluded, "excluded", paths=False)


def _table(data: bytes, path: Path, header: tuple[str, ...]) -> tuple[int, list[dict[str, str]]]:
    """The ``#<count>`` of the first line and the rows."""
    lines = text_lines(data, str(path), "\r\n")
    if not lines[0].startswith("#"):
        raise ValueError(f"{path}: first line must be '#<count>', got {lines[0]!r}")
    return decimal(lines[0][1:], f"{path} count"), table(lines[1:], ";", header, str(path), first=2)


def _video(
    root: Path,
    name: str,
    video: TthqVideo,
    path: Path,
    timeline: Timeline,
    split: Split,
) -> VideoLabels:
    keypoint_path = root / "annotations" / f"{name}_cut_keypoints.csv"
    event_path = root / "annotations" / f"{name}_cut_events.csv"
    keypoint_data, event_data = read_release(keypoint_path), read_release(event_path)
    # The authors state integer nominal rates; YouTube may serve e.g. 30000/1001.
    if round(timeline.rate) != video.fps or (timeline.width, timeline.height) != (video.width, video.height):
        raise ValueError(
            f"{path}: decoded {timeline.width}x{timeline.height} at {timeline.rate} fps, "
            f"the authors annotated {video.width}x{video.height} at {video.fps} fps"
        )
    cut_frames, rows = _table(keypoint_data, keypoint_path, KEYPOINT_COLUMNS)
    event_count, events = _table(event_data, event_path, ("frame", "event"))
    if event_count != len(events):
        raise ValueError(f"{event_path}: declares {event_count} events, has {len(events)} rows")
    start = next(
        (i for i in range(len(timeline.pts)) if timeline.boundary(i) >= video.cut_start_s), None
    )
    if start is None or start + cut_frames > len(timeline.pts):
        raise ValueError(f"{path}: cannot hold the {cut_frames}-frame cut at {video.cut_start_s}s")
    named: dict[int, set[str]] = defaultdict(set)
    for row in events:
        frame = decimal(row["frame"], f"{event_path} frame")
        if row["event"] not in TTHQ_EVENTS or not 0 <= frame < cut_frames:
            raise ValueError(f"{event_path}: unknown event {row['event']!r} or frame {frame} outside the cut")
        if row["event"] in named[frame]:
            raise ValueError(f"{event_path}: frame {frame} lists {row['event']!r} twice")
        named[frame].add(row["event"])
    typed = any(names & TTHQ_TYPED_EVENTS.keys() for names in named.values())
    flags: dict[int, dict[str, Any]] = {}
    for row in rows:
        frame = decimal(row["frame"], f"{keypoint_path} frame")
        flag = _FLAGS.get(row["ball center_flag"])
        if frame in flags or not 0 <= frame < cut_frames or flag is None:
            raise ValueError(f"{keypoint_path}: frame {frame} is repeated, outside the cut or has flag {row['ball center_flag']!r}")
        located = flag != 0
        where = f"{keypoint_path} frame {frame}"
        x, y = (decimal_fraction(row[f"ball center_{axis}"], where) for axis in "xy")
        if not located and (x, y) != (0.0, 0.0):
            raise ValueError(f"{where}: flag 0 marks no ball, but the centre is ({x}, {y})")
        flags[frame] = {
            "ball_flag": flag,
            "raw_x": x if located else None,
            "raw_y": y if located else None,
        }
    balls = sorted(frame for frame, row in flags.items() if row["ball_flag"] != 0)
    if not balls:
        raise ValueError(f"{keypoint_path}: no annotated ball; list the video under excluded instead")
    empty = {"ball_flag": None, "raw_x": None, "raw_y": None}
    fields: dict[int, dict[str, Any]] = {}
    for frame in sorted(flags.keys() | named.keys()):
        names = named.get(frame, set())
        base = flags.get(frame, empty)
        kinds = {TTHQ_TYPED_EVENTS[name] for name in names & TTHQ_TYPED_EVENTS.keys()}
        if len(kinds) > 1:
            raise ValueError(f"{event_path}: frame {frame} is both a hit and a bounce")
        located = base["ball_flag"] in (1, 2)
        fields[start + frame] = {
            **base,
            "source_events": tuple(sorted(names)),
            "event": kinds.pop() if kinds else "none" if located and typed else "unlabeled",
        }
    return VideoLabels(
        path=path,
        timeline=timeline,
        clip_prefix=f"tthq/{name}",
        split=split,
        row_model=TthqFrame,
        fields=fields,
        empty={**empty, "source_events": (), "event": "unlabeled"},
        header={
            "dataset": "tthq",
            "recording_id": name,
            "sport": "table_tennis",
            "source_video": path.relative_to(root).as_posix(),
            "youtube_id": video.youtube_id,
            "cut_start_seconds": video.cut_start_s,
            "cut_first_frame": start,
            "events_sha256": bytes_sha256(event_data),
            "annotation_sha256": bytes_sha256(keypoint_data),
            "media_sha256": sha256(path),
        },
    )


def tthq_videos(config: Tthq, root: Path) -> Release:
    """Every configured video, and the two CSVs of each excluded name (excluded);
    every annotation file must be configured or excluded."""
    # Both directories are read whole, so no unread entry may lie inside them.
    check_skipped(root, check_tree(root, ("annotations", "videos"), config.unread), frozenset())
    configured = set(config.videos)
    if configured & config.excluded.keys():
        raise ValueError(f"TTHQ videos both used and excluded: {sorted(configured & config.excluded.keys())}")
    expected = {
        "annotations": {
            f"{name}_cut_{kind}.csv"
            for name in configured | config.excluded.keys()
            for kind in ("keypoints", "events")
        },
        "videos": {f"{name}_{video.youtube_id}.mp4" for name, video in config.videos.items()},
    }
    for directory, wanted in expected.items():
        entries = list((root / directory).iterdir())
        found = {path.name for path in entries if path.is_file()}
        if len(found) != len(entries) or found != wanted:
            raise ValueError(
                f"TTHQ {directory}/: unconfigured {sorted({p.name for p in entries} - wanted)}, "
                f"absent {sorted(wanted - found)}"
            )
    split_of = {name: split for split, names in config.split.items() for name in names}
    if sorted(split_of) != sorted(configured) or sum(map(len, config.split.values())) != len(split_of):
        raise ValueError("TTHQ split must assign every configured video once")
    names = sorted(config.videos)
    paths = [root / "videos" / f"{name}_{config.videos[name].youtube_id}.mp4" for name in names]
    versions = media_versions(paths)
    timelines = probe_all(paths, config.workers)
    videos = [
        _video(root, name, config.videos[name], path, timelines[path], split_of[name])
        for name, path in zip(names, paths, strict=True)
    ]
    excluded = {
        f"annotations/{name}_cut_{kind}.csv": reason
        for name, reason in config.excluded.items()
        for kind in ("keypoints", "events")
    }
    return Release(videos, excluded, versions)
