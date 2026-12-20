"""Ball-YOLO sport-ball videos and YOLO labels (tennis and table tennis) -> the ``ball_yolo`` dataset.

The videos are the original (unblurred) files of the GitHub repository, whose
names match the label folders. The Zenodo video release is face-blurred and
renamed (``tennis_0.mp4``, ...); it is not read here.

Each configured subset has ``<videos>/<name>.mp4|.avi`` and
``<labels>/<folder>/<name>_<index>.txt``, where ``folder`` is ``name`` or, for
a misspelled release folder, its ``label_aliases`` key; a folder and an alias
naming one video stop the build. Every entry of ``root`` is a subset directory,
on the way to one, or listed in ``unread`` (with its reason); the
``excluded_folders`` were not fetched. An ``unread`` entry inside a subset
directory must be one of its direct entries, which the listing skips; any other
(a label file, say) stops the build instead of being read. File names must match whole, and an index
or part written with a leading zero (``rally_07.txt`` beside ``rally_7.txt``)
stops the build. A video too large for the release is split into
``<name>_(1).mp4``, ``<name>_(2).mp4``, ... whose frames continue one
numbering; an unsplit video has no part number, so ``<name>_(0).mp4``, a gap, a lone
``<name>_(1).mp4``, or an unsplit file beside parts stops the build. ``index`` is the 0-based decoded frame; each line is a YOLO box
``class cx cy w h`` normalized to the frame size (``\n`` line ends, no empty
line, single spaces, numbers like ``0.5``, centres in ``[0, 1]``, sizes in
``(0, 1]``), and the ball is class ``0``. Every box of a label file is kept on
its frame; frames without a file have none (the release labels some videos on
every other frame). Clips are cut around single-box frames; a label file
further away (several boxes) stays in ``source.json`` (``outside_clips``), also
for a part without any single-box label, with the video's corrections. A part
that no label falls on after the corrections is excluded with that reason; its
length still places the later parts, so every part counts as probed. Each label
file is read once, and the folder hash comes from the bytes that were parsed.

Corrections. Some labels do not sit on the released video's frame of the same
index (measured per label, then checked by eye). ``label_shifts`` moves the
labels ``first..last`` of a video to decoded frame ``index + shift``;
``dropped_labels`` leaves labels without a reliable frame out (the transition
between shifts, a label a shift would put on a neighbour's frame, labels past
the released video's end); ``excluded_videos`` leaves out videos whose offsets
change too often to correct. Every range must cover a label, two ranges of a
video must not overlap and two labels must not land on one frame. Each clip
records its video's corrections and each frame the label number it shows.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Set
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import Field

from src.tasks.ball_detection.data.datasets.contracts import (
    BallYoloFrame,
    LabelShift,
    Split,
    Sport,
)
from src.tasks.ball_detection.data.datasets.external import (
    check_corrections,
    corrected_frame,
)
from src.tasks.base.annotation.contracts import Document

from .common import (
    Output,
    Release,
    VideoLabels,
    check_skipped,
    check_tree,
    decimal,
    decimal_fraction,
    media_versions,
    probe_all,
    read_release,
    reasons,
    release_path,
    sha256,
    text_lines,
)

BALL_CLASS = "0"
VIDEO_SUFFIXES = frozenset({".mp4", ".avi"})
_PART = re.compile(r"(?P<name>.+)_\((?P<part>[0-9]+)\)")


class Subset(Document):
    sport: Sport
    videos: str
    labels: str


class BallYolo(Output):
    dataset: Literal["ball_yolo"]
    subsets: dict[str, Subset]
    # Release folders that are neither fetched nor read (absent), with the reason.
    excluded_folders: dict[str, str]
    # Label folder -> video name where the release misspells one of them.
    label_aliases: dict[str, str]
    excluded_videos: dict[str, str]
    # [first, last, shift] and [first, last] label numbers; YAML gives lists.
    label_shifts: dict[str, list[Annotated[tuple[int, int, int], Field(strict=False)]]]
    dropped_labels: dict[str, list[Annotated[tuple[int, int], Field(strict=False)]]]
    split: dict[Split, list[str]]

    def model_post_init(self, __context: Any) -> None:
        super().model_post_init(__context)
        for name, subset in self.subsets.items():
            release_path(subset.videos, f"subset {name} videos")
            release_path(subset.labels, f"subset {name} labels")
        reasons(self.excluded_folders, "excluded_folders", paths=True)
        reasons(self.excluded_videos, "excluded_videos", paths=False)


class _Video:
    def __init__(self, subset: str, sport: Sport, name: str, parts: tuple[Path, ...], labels: Path) -> None:
        self.subset, self.sport, self.name, self.parts, self.labels = subset, sport, name, parts, labels


def _videos(
    root: Path, name: str, subset: Subset, aliases: dict[str, str], unread: Set[str]
) -> tuple[list[_Video], set[str]]:
    """Videos and label folders of one subset, and the ``unread`` entries
    (root-relative) skipped while listing its two directories."""
    videos_dir, labels_dir = root / subset.videos, root / subset.labels
    # Part number of each video file; ``None``: the recording is not split.
    parts: dict[str, list[tuple[int | None, Path]]] = {}
    skipped: set[str] = set()
    for path in sorted(videos_dir.iterdir()):
        if path.relative_to(root).as_posix() in unread:
            skipped.add(path.relative_to(root).as_posix())
            continue
        if path.suffix.lower() not in VIDEO_SUFFIXES or not path.is_file():
            raise ValueError(f"Unexpected entry among Ball-YOLO videos: {path}")
        match = _PART.fullmatch(path.stem)
        video, part = (match["name"], decimal(match["part"], str(path))) if match else (path.stem, None)
        parts.setdefault(video, []).append((part, path))
    labels: dict[str, Path] = {}
    for path in sorted(labels_dir.iterdir()):
        if path.relative_to(root).as_posix() in unread:
            skipped.add(path.relative_to(root).as_posix())
            continue
        if not path.is_dir():
            raise ValueError(f"Unexpected entry among Ball-YOLO labels: {path}")
        video = aliases.get(path.name, path.name)
        if video in labels:
            raise ValueError(f"Ball-YOLO {name}: label folders {labels[video].name} and {path.name} both name {video}")
        labels[video] = path
    if parts.keys() != labels.keys():
        raise ValueError(
            f"Ball-YOLO {name}: videos without labels {sorted(parts.keys() - labels.keys())}, "
            f"labels without video {sorted(labels.keys() - parts.keys())}"
        )
    result = []
    for video, numbered in sorted(parts.items()):
        if any(part is None for part, _ in numbered):
            # An unsplit recording is one file without a part number.
            if len(numbered) != 1:
                raise ValueError(f"Ball-YOLO {video}: an unsplit video and parts {sorted(p.name for _, p in numbered)}")
            files: tuple[Path, ...] = (numbered[0][1],)
        else:
            ordered = sorted((part, path) for part, path in numbered if part is not None)
            numbers = [part for part, _ in ordered]
            # A split recording has two or more parts: a lone (1) is no split video.
            if len(numbers) < 2 or numbers != list(range(1, len(numbers) + 1)):
                raise ValueError(f"Ball-YOLO {video}: parts must be (1)..(n) without gaps, n >= 2, got {numbers}")
            files = tuple(path for _, path in ordered)
        result.append(_Video(name, subset.sport, video, files, labels[video]))
    return result, skipped


def read_boxes(data: bytes, path: Path) -> list[dict[str, Any]]:
    """The class-0 boxes of one label file, read as the release writes them."""
    boxes = []
    for number, line in enumerate(text_lines(data, str(path), "\n"), 1):
        fields = line.split(" ")
        if len(fields) != 5 or fields[0] != BALL_CLASS:
            raise ValueError(f"{path} line {number}: expected 'class cx cy w h' of class {BALL_CLASS}, got {line!r}")
        cx, cy, w, h = (decimal_fraction(field, f"{path} line {number}") for field in fields[1:])
        if not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < w <= 1 and 0 < h <= 1):
            raise ValueError(f"{path} line {number}: box {line!r} leaves the normalized frame")
        boxes.append(dict(class_id=0, cx=cx, cy=cy, w=w, h=h))
    return boxes


def read_labels(video: _Video) -> tuple[dict[int, list[dict[str, Any]]], str]:
    """Boxes by label number and the folder hash of the same bytes; the whole file
    name must match and name a new number."""
    labels: dict[int, list[dict[str, Any]]] = {}
    digest = hashlib.sha256()
    pattern = re.compile(rf"{re.escape(video.name)}_([0-9]+)\.txt")
    for path in sorted(video.labels.iterdir()):
        found = pattern.fullmatch(path.name)
        if found is None or not path.is_file():
            raise ValueError(f"Unexpected Ball-YOLO label entry: {path!s:.200}")
        index = decimal(found.group(1), str(path))
        if index in labels:
            raise ValueError(f"{path}: label number {index} is given twice")
        data = read_release(path)
        labels[index] = read_boxes(data, path)
        digest.update(path.name.encode() + b"\0" + data + b"\0")
    return labels, digest.hexdigest()


def correct_labels(
    name: str,
    labels: dict[int, list[dict[str, Any]]],
    shifts: tuple[LabelShift, ...],
    dropped: tuple[tuple[int, int], ...],
) -> dict[int, int]:
    """Decoded frame -> the label number shown there after the configured corrections."""
    check_corrections(name, shifts, dropped)
    ranges = sorted([(shift.first, shift.last) for shift in shifts] + list(dropped))
    for first, last in ranges:
        if not any(first <= index <= last for index in labels):
            raise ValueError(f"Ball-YOLO {name}: correction range {[first, last]} covers no label")
    placed: dict[int, int] = {}
    for index in sorted(labels):
        frame = corrected_frame(index, shifts, dropped)
        if frame is None:
            continue
        if frame < 0:
            raise ValueError(f"Ball-YOLO {name}: label {index} is shifted before the first frame")
        if frame in placed:
            raise ValueError(f"Ball-YOLO {name}: labels {placed[frame]} and {index} land on frame {frame}")
        placed[frame] = index
    return placed


def ball_yolo_videos(config: BallYolo, root: Path) -> Release:
    """Every part of every kept video that has a label; the excluded videos' files
    and label folders, the parts no label falls on and the folders not fetched
    (excluded).

    A label folder has no single file: its hash covers the file names and contents."""
    subset_dirs = [path for subset in config.subsets.values() for path in (subset.videos, subset.labels)]
    nested = check_tree(root, subset_dirs, config.unread, config.excluded_folders)
    videos: list[_Video] = []
    skipped: set[str] = set()
    for name, subset in config.subsets.items():
        listed, passed = _videos(root, name, subset, config.label_aliases, nested)
        videos += listed
        skipped |= passed
    check_skipped(root, nested, skipped)
    unused = config.label_aliases.keys() - {video.labels.name for video in videos}
    names = [video.name for video in videos]
    corrected = config.label_shifts.keys() | config.dropped_labels.keys()
    unknown = (corrected | config.excluded_videos.keys()) - set(names)
    if unused or len(names) != len(set(names)) or unknown or corrected & config.excluded_videos.keys():
        raise ValueError(
            f"Ball-YOLO: unused aliases {sorted(unused)}, duplicate names, unknown corrections {sorted(unknown)} "
            f"or excluded videos with corrections {sorted(corrected & config.excluded_videos.keys())}"
        )
    excluded = {
        path.relative_to(root).as_posix(): config.excluded_videos[video.name]
        for video in videos
        if video.name in config.excluded_videos
        for path in (*video.parts, video.labels)
    }
    videos = [video for video in videos if video.name not in config.excluded_videos]
    split_of = {video: split for split, members in config.split.items() for video in members}
    if sorted(split_of) != sorted(video.name for video in videos) or sum(map(len, config.split.values())) != len(split_of):
        raise ValueError("Ball-YOLO split must assign every kept video once")
    parts = [part for video in videos for part in video.parts]
    versions = media_versions(parts)
    timelines = probe_all(parts, config.workers)
    result: list[VideoLabels] = []
    unlabelled: dict[str, str] = {}
    for video in videos:
        first = timelines[video.parts[0]]
        if any((timelines[p].width, timelines[p].height) != (first.width, first.height) for p in video.parts):
            raise ValueError(f"Ball-YOLO {video.name}: parts differ in size")
        shifts = tuple(LabelShift(first=a, last=b, shift=c) for a, b, c in config.label_shifts.get(video.name, ()))
        dropped = tuple(tuple(span) for span in config.dropped_labels.get(video.name, ()))
        labels, annotation_sha256 = read_labels(video)
        placed = correct_labels(video.name, labels, shifts, dropped)  # type: ignore[arg-type]
        total = sum(len(timelines[part].pts) for part in video.parts)
        beyond = sorted(frame for frame in placed if frame >= total)
        if beyond:
            raise ValueError(f"Ball-YOLO {video.name}: labels for frames {beyond[:5]} beyond its {total} frames")
        offset = 0
        kept = 0
        for number, part in enumerate(video.parts, start=1):
            timeline = timelines[part]
            local = {
                frame - offset: index for frame, index in placed.items() if offset <= frame < offset + len(timeline.pts)
            }
            single = sorted(frame for frame, index in local.items() if len(labels[index]) == 1)
            prefix = f"ball_yolo/{video.subset}/{video.name}"
            kept += bool(single)
            if local:
                result.append(
                    VideoLabels(
                        path=part,
                        timeline=timeline,
                        clip_prefix=prefix if len(video.parts) == 1 else f"{prefix}/part{number}",
                        split=split_of[video.name],
                        row_model=BallYoloFrame,
                        fields={frame: {"label_index": index, "boxes": labels[index]} for frame, index in local.items()},
                        empty={"label_index": None, "boxes": ()},
                        header={
                            "dataset": "ball_yolo",
                            "recording_id": video.name,
                            "sport": video.sport,
                            "subset": video.subset,
                            "part": None if len(video.parts) == 1 else number,
                            "part_frame_offset": offset,
                            "label_shifts": shifts,
                            "dropped_labels": dropped,
                            "source_video": part.relative_to(root).as_posix(),
                            "annotation_sha256": annotation_sha256,
                            "media_sha256": sha256(part),
                        },
                    )
                )
            else:
                # Probed all the same: its length places the later parts.
                unlabelled[part.relative_to(root).as_posix()] = (
                    f"no label of {video.name} falls on this part after the corrections"
                )
            offset += len(timeline.pts)
        if not kept:
            raise ValueError(f"Ball-YOLO {video.name}: no single-ball label")
    return Release(result, {**config.excluded_folders, **excluded, **unlabelled}, versions)
