"""Long released videos with sparse labels -> one stored camera-clip per labelled stretch.

External releases label a few thousand frames of videos that run for tens of
thousands. Frames with exactly one labelled ball no more than ``merge_gap``
apart share one clip, padded by ``context`` frames on both sides
(``is_target=False``); frames between the first and last such frame are
targets even without a label. Frame ``i`` of a clip is decoded frame
``source_frame_start + i`` of its video, in presentation order (``probe_video``);
its ``pts`` are the video's own timestamps. Every other frame the release
states (several boxes, an event, no ball) further away is kept in
``source.json`` as the row a clip would hold (``outside_clips``), so each
release record ends up in a clip or there.

Provenance: an annotation file is read once and both parsed and hashed from
those bytes (``read_release``); the file version (``file_version``) of every
probed video, whether or not it yields a clip, is taken before it is probed and
must be unchanged once all clips are encoded (``Release.probed``).

``unread`` release entries are never read: those inside a read directory must be
exactly the entries the source skipped while listing it (``check_skipped``). No
entry below the release root is a symbolic link (``check_tree``), so a read path
always holds its own bytes and never those of an unread or excluded entry.
Every configured release path (``root``, ``unread`` and each source's read and
absent paths) is a normalized relative POSIX path (``release_path``), so one
entry has one spelling and the sets compare entries, not spellings.

Which frames make clips is the reader's rule (``external.single_ball`` and
``external.stretches``), so the generator and the reader cut a video alike.

Images: decoded RGB, downscaled with ``INTER_AREA`` to ``max_height`` when
taller (the width must stay an integer), and stored as JPEG Q90.
"""

from __future__ import annotations

import hashlib
import os
import re
from collections.abc import Collection, Iterator, Mapping, Sequence, Set
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from multiprocessing import get_context
from pathlib import Path
from typing import Any, NamedTuple

import cv2
import numpy as np
from numpy.typing import NDArray
from pydantic import TypeAdapter

from src.tasks.ball_detection.data.datasets.contracts import (
    CLIP_MODEL,
    ExternalClip,
    ExternalFrame,
    FrameRecord,
    Index,
    OutsideRecord,
    Split,
    clip_paths,
)
from src.tasks.ball_detection.data.datasets.external import (
    Stretch,
    single_ball,
    stretches,
)
from src.tasks.ball_detection.data.datasets.integrity import file_hash
from src.tasks.ball_detection.data.datasets.writer import DatasetWriter
from src.tasks.base.annotation.contracts import Document, PositiveInt, relative_path
from src.tasks.base.annotation.media import Timeline, decode_range, probe_video
from src.utils.data.verification import FileVersion, file_version


class Segments(Document):
    context: Index
    merge_gap: PositiveInt

    def model_post_init(self, __context: Any) -> None:
        # Keeps the padded ranges of neighbouring clips disjoint.
        if self.merge_gap < 2 * self.context:
            raise ValueError("merge_gap must be at least twice the context")


def release_path(path: str, where: object) -> str:
    """A configured release path, normalized relative POSIX (no ``./``, ``..``, doubled or
    trailing ``/``): one entry, one spelling."""
    try:
        checked: str = relative_path(path)
    except ValueError:
        raise ValueError(f"{where}: {path!r} is not a normalized relative POSIX path") from None
    return checked


def reasons(items: Mapping[str, str], where: str, *, paths: bool) -> None:
    """Configured exclusions name each item once (normalized release paths when
    ``paths``) with a reason."""
    for item, reason in items.items():
        if paths:
            release_path(item, where)
        if not reason.strip():
            raise ValueError(f"{where}: {item!r} needs a reason")


class Output(Document):
    # The release directory below the data root, and where it comes from.
    root: str
    origin: str
    segments: Segments
    max_height: PositiveInt
    workers: PositiveInt
    # Release entries (POSIX paths below ``root``) that are not read, with the reason;
    # ``source.json`` records them among the excluded items.
    unread: dict[str, str]

    def model_post_init(self, __context: Any) -> None:
        release_path(self.root, "root")
        reasons(self.unread, "unread", paths=True)


_DECIMAL = re.compile(r"0|[1-9][0-9]*")
_FRACTION = re.compile(r"(?:0|[1-9][0-9]*)\.[0-9]+")


def decimal(text: str, where: str) -> int:
    """A non-negative integer written as the releases write one: ASCII digits, no sign,
    spaces or leading zeros, so two spellings never name one number."""
    if not _DECIMAL.fullmatch(text):
        raise ValueError(f"{where}: expected a non-negative integer, got {text!r}")
    return int(text)


def decimal_fraction(text: str, where: str) -> float:
    """A non-negative number written ``<digits>.<digits>`` (TTHQ coordinates, YOLO boxes),
    taken only when its float keeps the written value (the float's shortest spelling
    is the same number): ``1.0000000000000001`` would become 1.0 and a tiny non-zero
    value 0.0, so the bounds and the zero test then hold for the release's value."""
    if not _FRACTION.fullmatch(text):
        raise ValueError(f"{where}: expected a number like 12.0, got {text!r}")
    value = float(text)
    if Decimal(repr(value)) != Decimal(text):
        raise ValueError(f"{where}: {text} has no float of the same decimal value (nearest {value!r})")
    return value


def json_integer(value: object, where: str, *, minimum: int | None = None) -> int:
    """A JSON integer as the release writes it; refuses booleans, fractions and strings."""
    if type(value) is not int or (minimum is not None and value < minimum):
        raise ValueError(f"{where}: expected an integer{'' if minimum is None else f' >= {minimum}'}, got {value!r}")
    return value


def exact_float(value: int, where: str) -> float:
    """The stored float of an original integer; refuses one a float cannot hold exactly
    (beyond 2**53), so two different integers never store as the same value."""
    stored = float(value)
    if stored != value:
        raise ValueError(f"{where}: {value} has no exact float")
    return stored


def read_release(path: Path) -> bytes:
    """A release file's bytes, read once: parse and hash these, never the file again."""
    version = file_version(path)
    data = path.read_bytes()
    if file_version(path) != version or len(data) != version[2]:
        raise ValueError(f"{path}: changed while it was read")
    return data


def bytes_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def text_lines(data: bytes, where: str, newline: str) -> list[str]:
    """The lines of a release text file, written as the release writes them: UTF-8
    without a byte order mark, each line ended by ``newline``, none empty and no other
    line break, so a stray blank line or ``\\r`` is an error rather than skipped."""
    text = data.decode("utf-8")
    if text.startswith("\ufeff") or not text.endswith(newline):
        raise ValueError(f"{where}: expected UTF-8 lines ended by {newline!r}, without a byte order mark")
    lines = text[: -len(newline)].split(newline)
    for number, line in enumerate(lines, 1):
        if not line or "\r" in line or "\n" in line:
            raise ValueError(f"{where} line {number}: empty or with a stray line break: {line!r}")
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


def check_tree(
    root: Path, read: Collection[str], unread: Mapping[str, str], absent: Collection[str] = ()
) -> frozenset[str]:
    """Every entry below ``root`` is accounted for: a ``read`` path (the source checks
    what it holds), a directory on the way to one, or an ``unread`` path (with its
    reason); ``absent`` release paths were not fetched. Paths are relative POSIX.

    Returns the ``unread`` paths inside a read directory: the source lists that
    directory and must skip exactly these (``check_skipped``).
    """
    for path in (*read, *unread, *absent):
        release_path(path, root)
    check_no_links(root)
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
    return frozenset(unread.keys() - outside)


def check_no_links(root: Path) -> None:
    """No entry below ``root`` is a symbolic link, inside read directories too: a
    linked read path would show the bytes of an unread entry, or of a file outside
    the release, under its own name."""
    links: list[str] = []
    pending = [root]
    while pending:
        with os.scandir(pending.pop()) as entries:
            for entry in entries:
                if entry.is_symlink():
                    links.append(Path(entry.path).relative_to(root).as_posix())
                elif entry.is_dir(follow_symlinks=False):
                    pending.append(Path(entry.path))
    if links:
        raise ValueError(f"{root}: symbolic links in the release {sorted(links)[:5]} ({len(links)} in all)")


def check_skipped(root: Path, nested: Set[str], skipped: Set[str]) -> None:
    """The ``unread`` paths inside read directories (``check_tree``) are the entries
    the source skipped while listing them: an unread path it reads anyway would be
    recorded as excluded and still be read."""
    if nested != skipped:
        raise ValueError(
            f"{root}: unread entries read anyway {sorted(nested - skipped)}, skipped without an unread reason "
            f"{sorted(skipped - nested)}"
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
    # Clip fields other than the stretch, size, timing and dataset paths.
    header: Mapping[str, Any]


def media_versions(paths: Sequence[Path]) -> dict[Path, FileVersion]:
    """File versions of the videos, taken before they are probed."""
    return {path: file_version(path) for path in paths}


class Release(NamedTuple):
    """What a source read from its release."""

    videos: list[VideoLabels]
    # Release items that yield no clip, with the reason.
    excluded: dict[str, str]
    # Every probed video (its length or size shaped the result, clip or not) and its
    # file version before probing; each must be unchanged once all clips are encoded.
    probed: Mapping[Path, FileVersion]


_OUTSIDE = TypeAdapter(OutsideRecord)
# Clip header fields an outside record repeats, so its rows are checked as clip rows are.
_OUTSIDE_HEADER = {"ball_yolo": ("recording_id", "part_frame_offset", "label_shifts", "dropped_labels")}


def video_stretches(video: VideoLabels, segments: Segments) -> list[Stretch]:
    """The clips of ``video``: the stretches of the frames whose stated row has a single
    ball, as the reader judges a row (``single_ball``)."""
    if not video.fields:
        raise ValueError(f"{video.path}: the release states no frame of this video")
    frame_count = len(video.timeline.pts)
    if min(video.fields) < 0 or max(video.fields) >= frame_count:
        raise ValueError(f"{video.path}: stated frames exceed its {frame_count} decoded frames")
    size = (video.timeline.width, video.timeline.height)
    single = [
        frame
        for frame, fields in sorted(video.fields.items())
        if single_ball(_stated_row(video, frame, fields), size)
    ]
    cut: list[Stretch] = stretches(single, frame_count, segments.context, segments.merge_gap)
    return cut


def _stated_row(video: VideoLabels, frame: int, fields: Mapping[str, Any]) -> ExternalFrame:
    row: ExternalFrame = video.row_model.model_validate(
        {**fields, "frame_index": frame, "pts": video.timeline.pts[frame], "is_target": False}
    )
    return row


def outside_clips(video: VideoLabels, cut: Sequence[Stretch]) -> OutsideRecord | None:
    """The stated frames of ``video`` that no stretch holds, as clip rows with video frames."""
    held = {frame for stretch in cut for frame in range(stretch.start, stretch.stop)}
    rows = [_stated_row(video, frame, fields) for frame, fields in sorted(video.fields.items()) if frame not in held]
    if not rows:
        return None
    keys = ("dataset", "source_video", *_OUTSIDE_HEADER.get(video.header["dataset"], ()))
    header = {key: video.header[key] for key in keys}
    outside: OutsideRecord = _OUTSIDE.validate_python(
        {**header, "native_size": (video.timeline.width, video.timeline.height), "rows": tuple(rows)}
    )
    return outside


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
    plans: Sequence[tuple[VideoLabels, Sequence[Stretch]]],
    output: Output,
    probed: Mapping[Path, FileVersion],
    *,
    label: str,
) -> list[tuple[ExternalClip, Split]]:
    """Encode every stretch of every video in parallel; records keep video and stretch order.
    Every probed video must still be the file that was probed once all are encoded."""
    unprobed = [str(video.path) for video, _ in plans if video.path not in probed]
    if unprobed:
        raise ValueError(f"{label}: videos without a version taken before probing: {unprobed[:5]}")
    cv2.setNumThreads(1)
    jobs: list[tuple[VideoLabels, Stretch]] = [(video, stretch) for video, cut in plans for stretch in cut]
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
    changed = [str(path) for path, version in sorted(probed.items()) if file_version(path) != version]
    if changed:
        raise ValueError(f"{label}: videos changed while the dataset was built: {changed[:5]} ({len(changed)})")
    return records

