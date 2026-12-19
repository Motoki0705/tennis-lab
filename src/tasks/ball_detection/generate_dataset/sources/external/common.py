"""Long released videos with sparse labels -> one stored camera-clip per labelled stretch.

External releases label a few thousand frames of videos that run for tens of
thousands. Frames with exactly one labelled ball no more than ``merge_gap``
apart share one clip, padded by ``context`` frames on both sides
(``is_target=False``); frames between the first and last such frame are
targets even without a label. Frame ``i`` of a clip is decoded frame
``source_frame_start + i`` of its video, in presentation order (``probe_video``);
its ``pts`` are the video's own timestamps.

Images: decoded RGB, downscaled with ``INTER_AREA`` to ``max_height`` when
taller (the width must stay an integer), and stored as JPEG Q90.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Iterator, Mapping, Sequence
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
from fractions import Fraction
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from src.tasks.ball_detection.data.datasets.contracts import (
    CLIP_MODEL,
    ExternalClip,
    ExternalFrame,
    FrameRecord,
    Index,
    Split,
    clip_paths,
)
from src.tasks.ball_detection.data.datasets.integrity import file_hash
from src.tasks.ball_detection.data.datasets.writer import DatasetWriter
from src.tasks.base.annotation.contracts import Document, PositiveInt
from src.tasks.base.annotation.media import Timeline, decode_range, probe_video


class Segments(Document):
    context: Index
    merge_gap: PositiveInt

    def model_post_init(self, __context: Any) -> None:
        # Keeps the padded ranges of neighbouring clips disjoint.
        if self.merge_gap < 2 * self.context:
            raise ValueError("merge_gap must be at least twice the context")


class Output(Document):
    segments: Segments
    max_height: PositiveInt
    workers: PositiveInt
    # Release entries (POSIX paths below ``root``) that are not read, with the reason;
    # ``source.json`` records them among the excluded items.
    unread: dict[str, str]


@dataclass(frozen=True, slots=True)
class Stretch:
    start: int
    stop: int
    target_start: int
    target_stop: int


def stretches(frames: Sequence[int], frame_count: int, segments: Segments) -> list[Stretch]:
    ordered = sorted(set(frames))
    if not ordered:
        raise ValueError("No single-ball frames to cut into clips")
    if ordered[0] < 0 or ordered[-1] >= frame_count:
        raise ValueError(
            f"Labelled frames {ordered[0]}..{ordered[-1]} exceed the {frame_count} video frames"
        )
    runs: list[list[int]] = [[ordered[0]]]
    for frame in ordered[1:]:
        if frame - runs[-1][-1] <= segments.merge_gap:
            runs[-1].append(frame)
        else:
            runs.append([frame])
    return [
        Stretch(
            max(0, run[0] - segments.context),
            min(frame_count, run[-1] + 1 + segments.context),
            run[0],
            run[-1] + 1,
        )
        for run in runs
    ]


_DECIMAL = re.compile(r"0|[1-9][0-9]*")
_FRACTION = re.compile(r"(?:0|[1-9][0-9]*)\.[0-9]+")


def decimal(text: str, where: str) -> int:
    """A non-negative integer written as the releases write one: ASCII digits, no sign,
    spaces or leading zeros, so two spellings never name one number."""
    if not _DECIMAL.fullmatch(text):
        raise ValueError(f"{where}: expected a non-negative integer, got {text!r}")
    return int(text)


def decimal_fraction(text: str, where: str) -> float:
    """A non-negative number written ``<digits>.<digits>`` (TTHQ coordinates, YOLO boxes)."""
    if not _FRACTION.fullmatch(text):
        raise ValueError(f"{where}: expected a number like 12.0, got {text!r}")
    return float(text)


def json_integer(value: object, where: str, *, minimum: int | None = None) -> int:
    """A JSON integer as the release writes it; refuses booleans, fractions and strings."""
    if type(value) is not int or (minimum is not None and value < minimum):
        raise ValueError(f"{where}: expected an integer{'' if minimum is None else f' >= {minimum}'}, got {value!r}")
    return value


def text_lines(path: Path, newline: str) -> list[str]:
    """The lines of a release text file, written as the release writes them: UTF-8
    without a byte order mark, each line ended by ``newline``, none empty and no other
    line break, so a stray blank line or ``\\r`` is an error rather than skipped."""
    text = path.read_bytes().decode("utf-8")
    if text.startswith("﻿") or not text.endswith(newline):
        raise ValueError(f"{path}: expected UTF-8 lines ended by {newline!r}, without a byte order mark")
    lines = text[: -len(newline)].split(newline)
    for number, line in enumerate(lines, 1):
        if not line or "\r" in line or "\n" in line:
            raise ValueError(f"{path} line {number}: empty or with a stray line break: {line!r}")
    return lines


def table(
    lines: Sequence[str], delimiter: str, header: Sequence[str], where: str, *, first: int = 1
) -> list[dict[str, str]]:
    """Rows of an unquoted delimited table: the first line (file line ``first``) is
    exactly ``header`` and every row has exactly its fields (a split value or a
    missing one is an error)."""
    if not lines or lines[0].split(delimiter) != list(header):
        raise ValueError(f"{where}: expected the header {delimiter.join(header)!r}, got {lines[:1]}")
    rows = []
    for number, line in enumerate(lines[1:], first + 1):
        fields = line.split(delimiter)
        if len(fields) != len(header):
            raise ValueError(f"{where} line {number}: {len(fields)} fields, the header has {len(header)}")
        rows.append(dict(zip(header, fields, strict=True)))
    return rows


def check_tree(root: Path, read: Collection[str], unread: Mapping[str, str], absent: Collection[str] = ()) -> None:
    """Every entry below ``root`` is accounted for: a ``read`` path (the source checks
    what it holds), a directory on the way to one, or an ``unread`` path (with its
    reason); ``absent`` release paths were not fetched. Paths are relative POSIX.

    ``unread`` paths inside a read directory are left to the source that lists it.
    """
    outside = {path for path in unread if not any(path.startswith(f"{parent}/") for parent in read)}
    covered = set(read) | outside
    ancestors = {path.rsplit("/", depth)[0] for path in covered for depth in range(1, path.count("/") + 1)}
    if len(covered) != len(read) + len(outside) or covered & ancestors or covered & set(absent):
        raise ValueError(f"{root}: read, unread and absent paths must be distinct and not nested")
    unconfigured: list[str] = []
    pending = [""]
    while pending:
        directory = pending.pop()
        for entry in sorted((root / directory).iterdir()):
            name = f"{directory}/{entry.name}" if directory else entry.name
            if name in ancestors and entry.is_dir() and not entry.is_symlink():
                pending.append(name)
            elif name not in covered:
                unconfigured.append(name)
    missing = sorted(path for path in {*read, *unread} if not (root / path).exists())
    fetched = sorted(path for path in absent if (root / path).exists())
    if unconfigured or missing or fetched:
        raise ValueError(
            f"{root}: unconfigured {sorted(unconfigured)}, missing {missing}, present but not fetched {fetched}"
        )


def stored_size(width: int, height: int, max_height: int) -> tuple[int, int]:
    if height <= max_height:
        return width, height
    scaled = Fraction(width * max_height, height)
    if scaled.denominator != 1:
        raise ValueError(f"{width}x{height} cannot be downscaled to height {max_height} exactly")
    return int(scaled), max_height


def rate(value: Fraction) -> str:
    return str(value.numerator) if value.denominator == 1 else f"{value.numerator}/{value.denominator}"


def sha256(path: Path) -> str:
    digest: str = file_hash(path)[2]
    return digest


def probe_all(paths: Sequence[Path], workers: int) -> dict[Path, Timeline]:
    """Fully decoded timelines, probed in parallel processes."""
    if len(set(paths)) != len(paths):
        raise ValueError("Each video must be probed once")
    with ProcessPoolExecutor(
        max_workers=min(workers, len(paths)), mp_context=get_context("spawn")
    ) as pool:
        return dict(zip(paths, pool.map(probe_video, paths), strict=True))


@dataclass(frozen=True)
class VideoLabels:
    """What a release states about one video, by decoded frame index."""

    path: Path
    timeline: Timeline
    clip_prefix: str
    split: Split
    row_model: type[ExternalFrame]
    # Source fields of each stated frame and of the frames the source does not state.
    fields: Mapping[int, Mapping[str, Any]]
    empty: Mapping[str, Any]
    # Frames with exactly one labelled ball.
    single_ball: Sequence[int]
    # Clip fields other than the stretch, size, timing and dataset paths.
    header: Mapping[str, Any]


def _clip_header(video: VideoLabels, stretch: Stretch, size: tuple[int, int]) -> ExternalClip:
    timeline = video.timeline
    clip_id = f"{video.clip_prefix}/{stretch.start:06d}-{stretch.stop:06d}"
    shard, index = clip_paths(clip_id)
    clip = CLIP_MODEL.validate_python(
        {
            **video.header,
            "clip_id": clip_id,
            "frame_count": stretch.stop - stretch.start,
            "image_size": size,
            "native_size": (timeline.width, timeline.height),
            "fps": rate(timeline.rate),
            "time_base": rate(timeline.time_base),
            "shard": shard,
            "image_index": index,
            "annotation": f"annotations/{clip_id.split('/', 1)[1]}.jsonl",
            "source_frame_start": stretch.start,
        }
    )
    assert isinstance(clip, ExternalClip)
    return clip


def _rows(video: VideoLabels, stretch: Stretch) -> list[ExternalFrame]:
    return [
        video.row_model.model_validate(
            {
                **video.fields.get(frame, video.empty),
                "frame_index": frame - stretch.start,
                "pts": video.timeline.pts[frame],
                "is_target": stretch.target_start <= frame < stretch.target_stop,
            }
        )
        for frame in range(stretch.start, stretch.stop)
    ]


def _encode(
    writer: DatasetWriter, video: VideoLabels, stretch: Stretch, max_height: int
) -> ExternalClip:
    timeline = video.timeline
    size = stored_size(timeline.width, timeline.height, max_height)
    clip = _clip_header(video, stretch, size)
    rows = _rows(video, stretch)

    def frames() -> Iterator[tuple[FrameRecord, NDArray[np.uint8]]]:
        decoded = decode_range(video.path, timeline, stretch.start, stretch.stop)
        for row, frame in zip(rows, decoded, strict=True):
            image = np.asarray(frame.to_ndarray(format="bgr24"), dtype=np.uint8)
            if image.shape != (timeline.height, timeline.width, 3):
                raise ValueError(f"{video.path}: frame decodes to {image.shape}")
            if size != (timeline.width, timeline.height):
                image = np.asarray(cv2.resize(image, size, interpolation=cv2.INTER_AREA), np.uint8)
            yield row, image

    writer.encode_clip(clip, frames())
    return clip


def write_videos(
    writer: DatasetWriter,
    videos: Sequence[VideoLabels],
    output: Output,
    *,
    label: str,
) -> list[tuple[ExternalClip, Split]]:
    """Encode every stretch of every video in parallel; records keep video and stretch order."""
    cv2.setNumThreads(1)
    jobs: list[tuple[VideoLabels, Stretch]] = [
        (video, stretch)
        for video in videos
        for stretch in stretches(video.single_ball, len(video.timeline.pts), output.segments)
    ]
    records: list[tuple[ExternalClip, Split]] = []
    with ThreadPoolExecutor(max_workers=output.workers) as pool:
        futures: list[Future[ExternalClip]] = [
            pool.submit(_encode, writer, video, stretch, output.max_height)
            for video, stretch in jobs
        ]
        try:
            for done, (future, (video, _)) in enumerate(zip(futures, jobs, strict=True), 1):
                records.append((future.result(), video.split))
                if done % 500 == 0 or done == len(jobs):
                    print(f"{label}: encoded {done}/{len(jobs)} clips", flush=True)
        except BaseException:
            # Fail now instead of encoding the remaining clips of a doomed stage.
            pool.shutdown(wait=True, cancel_futures=True)
            raise
    return records

