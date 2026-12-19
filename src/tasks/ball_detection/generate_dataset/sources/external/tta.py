"""TTA_Tracking (TOTNet) ``train.json``/``test.json`` and match videos -> the ``tta`` dataset.

Layout below ``root`` (the Hugging Face snapshot): ``train.json``, ``test.json``
and ``videos/<video>``; every other entry of ``root`` is listed in ``unread`` with
its reason, and anything else stops the build. Each JSON entry is ``{video, [id,]
width, height, ball_pos: [{frame, ball_x, ball_y, visibility}]}``; ``frame`` is
the 0-based index of sequential decoding (the release's ``frame_extraction.py``),
i.e. the decoded presentation order. ``frame``, the coordinates and the frame
size are JSON integers in the release; anything else (a fraction, ``true``, a
string) is an error rather than truncated, and so is a key repeated in one
object. The visibility code and coordinates are kept as recorded;
``datasets/external.py`` maps them to balls (``V0`` is unresolved).

The split is the release's: ``test.json`` videos are test, ``train.json``
videos are train except ``val_videos``. The release splits by game, so one
match can have games in both train and test. ``test.json`` lists two videos
twice with identical labels; the duplicates are merged, conflicting entries are
an error. Clip and recording IDs are the file stems with characters outside
``[A-Za-z0-9_.-]`` replaced by ``_``; ``source_video`` keeps the file name.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Literal

from src.tasks.ball_detection.data.datasets.contracts import (
    ExternalSource,
    Split,
    TtaFrame,
)
from src.tasks.ball_detection.data.datasets.integrity import parse_json

from .common import Output, VideoLabels, check_tree, json_integer, probe_all, sha256

_ENTRY_KEYS = {"video", "width", "height", "ball_pos"}
_POINT_KEYS = {"frame", "ball_x", "ball_y", "visibility"}
_VISIBILITY = {"V0", "V1", "V2", "V3"}
RELEASES = ("train.json", "test.json")


class Tta(Output):
    dataset: Literal["tta"]
    root: str
    origin: str
    # train.json videos (file stems) held out for validation.
    val_videos: list[str]
    # Release videos that no JSON annotates.
    unannotated_videos: list[str]


def _entries(path: Path) -> dict[str, dict[str, Any]]:
    """Entries by video stem; ``parse_json`` refuses a key repeated in one object."""
    document = parse_json(path.read_bytes())
    if not isinstance(document, list):
        raise ValueError(f"{path}: expected a list of video entries")
    entries: dict[str, dict[str, Any]] = {}
    for entry in document:
        if not isinstance(entry, dict) or not _ENTRY_KEYS <= set(entry) <= _ENTRY_KEYS | {"id"}:
            raise ValueError(f"{path}: entry {str(entry)[:80]} is not an object with keys {sorted(_ENTRY_KEYS)} [and id]")
        if not isinstance(entry["video"], str) or not isinstance(entry["ball_pos"], list):
            raise ValueError(f"{path}: video {entry['video']!r} needs a string name and a list ball_pos")
        stem = entry["video"].removesuffix(".mp4")
        for key in ("width", "height"):
            json_integer(entry[key], f"{path}: {stem} {key}", minimum=1)
        if "id" in entry:
            json_integer(entry["id"], f"{path}: {stem} id", minimum=0)
        labels = {key: entry[key] for key in _ENTRY_KEYS}
        if stem in entries and entries[stem] != labels:
            raise ValueError(f"{path}: {stem} is listed twice with different labels")
        entries[stem] = labels
    return entries


def _fields(entry: dict[str, Any], path: Path, stem: str) -> dict[int, dict[str, Any]]:
    fields: dict[int, dict[str, Any]] = {}
    for point in entry["ball_pos"]:
        if not isinstance(point, dict) or set(point) != _POINT_KEYS or point["visibility"] not in _VISIBILITY:
            raise ValueError(f"{path}: {stem} has an unexpected point {point}")
        where = f"{path}: {stem} point {point}"
        frame = json_integer(point["frame"], where, minimum=0)
        if frame in fields:
            raise ValueError(f"{path}: {stem} labels frame {frame} twice")
        fields[frame] = {
            "visibility": point["visibility"],
            "raw_x": float(json_integer(point["ball_x"], where)),
            "raw_y": float(json_integer(point["ball_y"], where)),
        }
    return fields


def tta_videos(config: Tta, root: Path) -> tuple[list[VideoLabels], ExternalSource]:
    check_tree(root, (*RELEASES, "videos"), config.unread)
    train = _entries(root / "train.json")
    test = _entries(root / "test.json")
    if train.keys() & test.keys():
        raise ValueError(f"TTA videos in both train and test: {sorted(train.keys() & test.keys())}")
    if not set(config.val_videos) <= train.keys():
        raise ValueError(f"TTA val_videos must be train.json videos: {sorted(set(config.val_videos) - train.keys())}")
    splits: dict[str, Split] = {stem: "test" for stem in test}
    splits.update({stem: "val" if stem in config.val_videos else "train" for stem in train})
    entries = {**train, **test}
    files = sorted((root / "videos").iterdir())
    # The release mixes ``.mp4`` and ``.MP4``; anything else is unexpected.
    if any(path.suffix.lower() != ".mp4" or not path.is_file() for path in files):
        raise ValueError("TTA videos/ must contain only .mp4 files")
    present = {path.stem: path for path in files}
    unannotated = set(config.unannotated_videos)
    if len(present) != len(files) or unannotated & entries.keys():
        raise ValueError("TTA has two files with one stem or annotated videos listed as unannotated")
    unknown = present.keys() - entries.keys() - unannotated
    missing = (entries.keys() | unannotated) - present.keys()
    if unknown or missing:
        raise ValueError(f"TTA videos: unconfigured {sorted(unknown)}, absent {sorted(missing)}")
    stems = sorted(entries)
    # Clip IDs allow ``[A-Za-z0-9_.-]``; one release name has a space ("von Einem").
    ids = {stem: re.sub(r"[^A-Za-z0-9_.-]", "_", stem) for stem in stems}
    if len(set(ids.values())) != len(ids):
        raise ValueError("TTA video names collide after replacing characters outside [A-Za-z0-9_.-]")
    timelines = probe_all([present[stem] for stem in stems], config.workers)
    hashes = {name: sha256(root / name) for name in RELEASES}
    videos: list[VideoLabels] = []
    for stem in stems:
        path = present[stem]
        timeline = timelines[path]
        entry = entries[stem]
        release = "test.json" if splits[stem] == "test" else "train.json"
        if (timeline.width, timeline.height) != (entry["width"], entry["height"]):
            raise ValueError(f"{path}: decodes to {timeline.width}x{timeline.height}, labelled {entry['width']}x{entry['height']}")
        fields = _fields(entry, root / release, stem)
        videos.append(
            VideoLabels(
                path=path,
                timeline=timeline,
                clip_prefix=f"tta/{ids[stem]}",
                split=splits[stem],
                row_model=TtaFrame,
                fields=fields,
                empty={"visibility": None, "raw_x": None, "raw_y": None},
                single_ball=sorted(fields),
                header={
                    "dataset": "tta",
                    "recording_id": ids[stem],
                    "sport": "table_tennis",
                    "source_video": path.relative_to(root).as_posix(),
                    "release_file": release,
                    "annotation_sha256": hashes[release],
                    "media_sha256": sha256(path),
                },
            )
        )
    source = ExternalSource(
        dataset="tta",
        origin=config.origin,
        original_root=config.root,
        label_origin="manual",
        segment_context=config.segments.context,
        segment_merge_gap=config.segments.merge_gap,
        max_height=config.max_height,
        excluded=dict(
            sorted(
                {
                    **{f"videos/{present[stem].name}": "no release JSON annotates it" for stem in unannotated},
                    **config.unread,
                }.items()
            )
        ),
    )
    return videos, source

