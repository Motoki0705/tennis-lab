"""Readers of every ball dataset source with one sample type and lazy shard access."""

from __future__ import annotations

import io
import os
from collections import defaultdict
from collections.abc import Collection, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Literal, cast

import cv2
import numpy as np
from numpy.typing import NDArray

from src.tasks.ball_detection.data.datasets.contracts import (
    CLIP_MODEL,
    DATASETS,
    EXTERNAL_DATASETS,
    SOURCE_FILE,
    SPLITS,
    BallObservation,
    Camera,
    ClipMetadata,
    DatasetName,
    Event,
    ExternalClip,
    ExternalFrame,
    ExternalSource,
    FrameRecord,
    MeijiClip,
    MeijiClipInfo,
    MeijiFrame,
    ReviewNotes,
    Size,
    Split,
    TrackNetFrame,
    WebFrame,
    WebPresence,
    validate_clip_paths,
)
from src.tasks.ball_detection.data.datasets.events import AdoptedEvent, ClipEvents
from src.tasks.ball_detection.data.datasets.external import (
    check_source,
    check_videos,
    external_balls,
    external_break,
    external_event,
)
from src.tasks.ball_detection.data.datasets.integrity import Inventory, parse_json
from src.tasks.ball_detection.data.datasets.jpeg import check_jpeg
from src.tasks.ball_detection.data.datasets.rows import (
    check_frames,
    json_lines,
    read_frames,
)
from src.tasks.base.annotation.contracts import Document, relative_path
from src.utils.data.verification import FileVersion, file_version, stat_version

CLIPS_FILE = "clips.jsonl"
SPLITS_FILE = "splits.json"
JPEG_INDEX_DTYPE: np.dtype[np.int64] = np.dtype("<i8")


class Splits(Document):
    train: list[str]
    val: list[str]
    test: list[str]

    def by_clip(self) -> dict[str, Split]:
        membership: dict[str, Split] = {}
        for split in SPLITS:
            for clip_id in getattr(self, split):
                if clip_id in membership:
                    raise ValueError(f"{clip_id}: duplicate split membership")
                membership[clip_id] = split
        return membership


def check_image_index(
    offset: NDArray[np.int64],
    length: NDArray[np.int64],
    frames: int,
    shard_size: int,
) -> None:
    if offset.dtype != JPEG_INDEX_DTYPE or length.dtype != JPEG_INDEX_DTYPE:
        raise ValueError("JPEG offsets and lengths must be little-endian int64")
    if frames <= 0 or offset.shape != (frames,) or length.shape != (frames,):
        raise ValueError("JPEG index must cover every frame exactly once")
    if (
        offset[0] != 0
        or np.any(offset < 0)
        or np.any(offset >= shard_size)
        or np.any(length <= 0)
        or not np.array_equal(length[:-1], np.diff(offset))
        or length[-1] != shard_size - offset[-1]
    ):
        raise ValueError(
            "JPEG byte ranges must be contiguous from zero to shard length"
        )


def _load_image_index(
    clip: ClipMetadata, inventory: Inventory
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    with np.load(
        io.BytesIO(inventory.read(clip.image_index)), allow_pickle=False
    ) as index:
        if sorted(index.files) != ["length", "offset"]:
            raise ValueError(
                f"{clip.image_index}: expected exactly offset and length arrays"
            )
        offset, length = index["offset"], index["length"]
    check_image_index(
        offset, length, clip.frame_count, inventory.versions[clip.shard][2]
    )
    return offset, length


def decode_bgr(jpeg: bytes, size: Size) -> NDArray[np.uint8]:
    check_jpeg(jpeg)
    payload = np.frombuffer(jpeg, dtype=np.uint8)
    image = cv2.imdecode(payload, cv2.IMREAD_COLOR)
    if image is None or image.shape != (size[1], size[0], 3):
        raise ValueError(f"JPEG does not decode to {size[0]}x{size[1]}")
    return cast(NDArray[np.uint8], image)


@dataclass(frozen=True, slots=True)
class ImageRef:
    path: Path
    offset: int
    length: int
    size: Size
    _version: FileVersion

    def _read_range(self) -> bytes:
        with self.path.open("rb") as stream:
            if stat_version(os.fstat(stream.fileno())) != self._version:
                raise ValueError(f"{self.path}: shard changed since dataset open")
            stream.seek(self.offset)
            jpeg = stream.read(self.length)
            if (
                len(jpeg) != self.length
                or stat_version(os.fstat(stream.fileno())) != self._version
            ):
                raise ValueError(f"{self.path}: shard changed during reading")
        return jpeg

    def read_jpeg(self) -> bytes:
        jpeg = self._read_range()
        check_jpeg(jpeg)
        return jpeg

    def read_bgr(self) -> NDArray[np.uint8]:
        return decode_bgr(self._read_range(), self.size)


@dataclass(frozen=True, slots=True)
class BallSample:
    dataset: DatasetName
    clip_id: str
    recording_id: str
    camera_id: str | None
    frame_index: int
    split: Split
    image: ImageRef
    image_size: Size
    native_size: Size
    pts: int
    time_base: Fraction
    fps: Fraction
    source_frame_index: int | None
    source_pts: int | None
    source_time_base: Fraction | None
    annotation_pts: int | None
    annotation_time_seconds: float | None
    is_target: bool
    annotated: bool
    reviewed: bool | None
    notes: str | None
    balls: tuple[BallObservation, ...]
    absence_reason: (
        Literal["not_visible", "out_of_frame", "no_active_ball", "absent"] | None
    )
    event: Event
    events: tuple[AdoptedEvent, ...] | None
    break_before: bool | None
    presence: WebPresence | None
    review_notes: ReviewNotes | None

    @property
    def presence_unknown(self) -> bool:
        """An explicit unknown decision is distinct from unrecorded presence."""
        return self.presence == "unknown"

    @property
    def has_blocking_note(self) -> bool:
        return self.review_notes is not None and any(
            note.blocking for note in self.review_notes
        )


class CameraClip:
    """A validated clip with random access in presentation-frame order."""

    def __init__(
        self,
        metadata: ClipMetadata,
        split: Split,
        inventory: Inventory,
        info: MeijiClipInfo | None,
        events: ClipEvents | None,
    ) -> None:
        self.metadata = metadata
        self.split = split
        self.info = info
        self.events = events
        self.fps = Fraction(metadata.fps)
        self.time_base = Fraction(metadata.time_base)
        self._source_time_base = (
            Fraction(metadata.source_time_base)
            if metadata.dataset == "web" and metadata.source_time_base
            else None
        )
        self._camera: Camera | None = None
        if info is not None:
            self._camera = next(
                camera
                for camera in info.cameras
                if camera.camera_id == metadata.camera_id
            )
        events_by_frame: dict[int, list[AdoptedEvent]] = defaultdict(list)
        if events is not None:
            for event in events.events:
                events_by_frame[event.frame].append(event)
        self._events_at = {
            frame: tuple(rows) for frame, rows in events_by_frame.items()
        }
        self.shard_sha256 = inventory.entries[metadata.shard][1]
        self._shard = inventory.path(metadata.shard)
        self._version = inventory.versions[metadata.shard]
        self._offset, self._length = _load_image_index(metadata, inventory)
        self.rows = read_frames(metadata, inventory.read(metadata.annotation))
        check_frames(metadata, self.rows)

    def __len__(self) -> int:
        count: int = self.metadata.frame_count
        return count

    def __iter__(self) -> Iterator[BallSample]:
        return (self[index] for index in range(len(self)))

    def __getitem__(self, index: int) -> BallSample:
        if not 0 <= index < len(self):
            raise IndexError(f"{self.metadata.clip_id}: no frame {index}")
        row: FrameRecord = self.rows[index]
        clip = self.metadata
        source_index = None
        source_pts = None
        annotation_pts = None
        annotation_time_seconds = None
        is_target = annotated = True
        reviewed: bool | None = None
        notes: str | None = None
        review_notes: ReviewNotes | None = None
        presence: WebPresence | None = None
        absence: (
            Literal["not_visible", "out_of_frame", "no_active_ball", "absent"] | None
        ) = None
        event: Event = "unlabeled"
        segment_break: bool | None = False

        if isinstance(row, WebFrame):
            source_index, source_pts = row.source_frame_index, row.source_pts
            is_target, reviewed = row.is_target, row.reviewed
            annotated = row.reviewed if row.reviewed is not None else True
            presence, segment_break = row.presence, row.break_before
            if isinstance(row.notes, str):
                notes = row.notes
            else:
                review_notes = row.notes
                notes = "\n".join(note.text for note in review_notes)
            balls = row.balls
            if row.presence in ("no_active_ball", "absent"):
                absence = row.presence
            if row.boundaries is not None:
                hits = set(row.boundaries).intersection({"hit", "bounce"})
                if len(hits) == 1:
                    event = "hit" if "hit" in hits else "bounce"
            if len(balls) == 1 and balls[0].kind == "out_of_frame":
                absence = "out_of_frame"
        elif isinstance(row, TrackNetFrame):
            balls = ()
            event = row.event
            if row.kind is None:
                absence = "not_visible"
            else:
                assert row.stored_x is not None and row.stored_y is not None
                native = (
                    None
                    if row.raw_x is None or row.raw_y is None
                    else (float(row.raw_x), float(row.raw_y))
                )
                balls = (
                    BallObservation(
                        track_id="ball",
                        kind=row.kind,
                        xy_image=(row.stored_x, row.stored_y),
                        xy_native=native,
                        occluded=row.kind == "occlusion_estimated",
                        reported_visibility=row.visibility,
                        support_frames=None,
                        confidence=None,
                    ),
                )
        elif isinstance(row, MeijiFrame):
            assert self._camera is not None
            source_index = self._camera.source_frame_start + index
            annotation_pts, annotation_time_seconds = (
                row.annotation_pts,
                row.time_seconds,
            )
            notes, segment_break, balls = row.notes, row.break_before, (row.point,)
        elif isinstance(row, ExternalFrame):
            assert isinstance(clip, ExternalClip)
            source_index = clip.source_frame_start + index
            is_target = row.is_target
            balls = external_balls(clip, row)
            # A frame is annotated where the source labels a ball; none states an empty frame.
            annotated = bool(balls)
            event = external_event(row)
            segment_break = external_break(row)
        else:
            raise ValueError(f"{clip.clip_id}: unexpected row type {type(row).__name__}")
        image = ImageRef(
            self._shard,
            int(self._offset[index]),
            int(self._length[index]),
            clip.image_size,
            self._version,
        )
        return BallSample(
            clip.dataset,
            clip.clip_id,
            clip.recording_id,
            clip.camera_id,
            index,
            self.split,
            image,
            clip.image_size,
            clip.native_size,
            row.pts,
            self.time_base,
            self.fps,
            source_index,
            source_pts,
            self._source_time_base,
            annotation_pts,
            annotation_time_seconds,
            is_target,
            annotated,
            reviewed,
            notes,
            balls,
            absence,
            event,
            None if self.events is None else self._events_at.get(index, ()),
            segment_break,
            presence,
            review_notes,
        )


def open_dataset(root: Path, *, expected_digest: str | None = None) -> BallDataset:
    """Select the source from the declared dataset directory name."""
    for source in DATASETS:
        if root.name == source:
            return BallDataset(root, source, expected_digest=expected_digest)
    raise ValueError(f"Expected a directory named after a dataset {DATASETS}, got {root}")


class BallDataset:
    """Open one source and verify its inventory. Read camera-clips on demand.

    ``clip_ids`` limits the dataset to those clips: the times and events shared by
    other clips stay unread, and reading another clip fails. The file list, the clip
    metadata and the split membership are checked for the whole source either way.
    """

    def __init__(
        self,
        root: Path,
        dataset: DatasetName,
        *,
        expected_digest: str | None = None,
        clip_ids: Collection[str] | None = None,
    ) -> None:
        self.dataset = dataset
        self._readable = None if clip_ids is None else frozenset(clip_ids)
        self._inventory = Inventory(root, expected_digest)
        self._verified_shards: set[str] = set()
        clips = tuple(
            CLIP_MODEL.validate_python(row)
            for row in json_lines(self._inventory.read(CLIPS_FILE))
        )
        by_id = {clip.clip_id: clip for clip in clips}
        if (
            not clips
            or len(by_id) != len(clips)
            or any(clip.dataset != dataset for clip in clips)
        ):
            raise ValueError(f"{root}: empty, duplicate or wrong-source clip metadata")
        self.clips: tuple[ClipMetadata, ...] = clips
        self._by_id: dict[str, ClipMetadata] = by_id
        self.splits = Splits.model_validate(
            parse_json(self._inventory.read(SPLITS_FILE))
        )
        self._membership: dict[str, Split] = self.splits.by_clip()
        if self._membership.keys() != by_id.keys():
            raise ValueError(f"{root}: split membership and clip IDs differ")

        referenced = {CLIPS_FILE, SPLITS_FILE}
        group_splits: dict[str, Split] = {}
        cameras_by_clip: dict[str, list[MeijiClip]] = defaultdict(list)
        for clip in clips:
            paths = validate_clip_paths(clip)
            if referenced & paths:
                raise ValueError(f"{clip.clip_id}: reused per-camera data file")
            referenced.update(paths)
            split_unit = clip.recording_id
            if isinstance(clip, MeijiClip):
                cameras_by_clip[clip.clip_info].append(clip)
                if clip.recording_kind == "4cam":
                    split_unit = clip.clip_id.rsplit("/", 1)[0]
            split = self._membership[clip.clip_id]
            if group_splits.setdefault(split_unit, split) != split:
                raise ValueError(f"{clip.clip_id}: split unit crosses splits")

        self.source: ExternalSource | None = None
        if dataset in EXTERNAL_DATASETS:
            self.source = ExternalSource.model_validate(
                parse_json(self._inventory.read(SOURCE_FILE))
            )
            if self.source.dataset != dataset:
                raise ValueError(f"{root}: source document names {self.source.dataset}")
            check_source(self.source, [clip for clip in clips if isinstance(clip, ExternalClip)])
            referenced.add(SOURCE_FILE)

        self._info: dict[str, MeijiClipInfo] = {}
        self._events: dict[str, ClipEvents] = {}
        self._cameras_by_clip = dict(cameras_by_clip)
        self._checked_axes: set[str] = set()
        for path, cameras in cameras_by_clip.items():
            event_path = cameras[0].events
            referenced.add(path)
            if event_path is not None:
                referenced.add(event_path)
            if not any(self._is_readable(camera.clip_id) for camera in cameras):
                continue
            info = MeijiClipInfo.model_validate(parse_json(self._inventory.read(path)))
            events = (
                None
                if event_path is None
                else ClipEvents.model_validate(
                    parse_json(self._inventory.read(event_path))
                )
            )
            _check_shared_clip(info, cameras, events)
            self._info[path] = info
            if event_path is not None and events is not None:
                self._events[event_path] = events
        if referenced != self._inventory.entries.keys():
            raise ValueError(f"{root}: unreferenced or missing dataset files")

    @property
    def root(self) -> Path:
        root: Path = self._inventory.root
        return root

    def _is_readable(self, clip_id: str) -> bool:
        return self._readable is None or clip_id in self._readable

    def metadata(self, clip_id: str) -> ClipMetadata:
        return self._by_id[clip_id]

    def split_of(self, clip_id: str) -> Split:
        return self._membership[clip_id]

    def file_digest(self, name: str) -> str:
        digest: str = self._inventory.entries[name][1]
        return digest

    @property
    def digest(self) -> str:
        digest: str = self._inventory.manifest.digest
        return digest

    def shard_digest(self, clip_id: str) -> str:
        """Return the recorded SHA-256 without rereading image bytes."""
        return self.file_digest(self._by_id[clip_id].shard)

    def verify_shard(self, clip_id: str) -> None:
        """Verify once per opened dataset before display, never during annotation scans."""
        name = self._by_id[clip_id].shard
        if name not in self._verified_shards:
            self._inventory.verify_file(name)
            self._verified_shards.add(name)
        elif file_version(self._inventory.path(name)) != self._inventory.versions[name]:
            raise ValueError(f"{name}: shard changed since verification")

    @property
    def file_count(self) -> int:
        return len(self._inventory.entries)

    def split_clips(self, split: Split) -> tuple[ClipMetadata, ...]:
        if split not in SPLITS:
            raise ValueError(f"Unknown split {split!r}")
        return tuple(
            clip for clip in self.clips if self._membership[clip.clip_id] == split
        )

    def read_clip(self, clip_id: str) -> CameraClip:
        clip = self._by_id[clip_id]
        if not self._is_readable(clip_id):
            raise ValueError(f"{clip_id}: not one of the clips this dataset was opened for")
        info = events = None
        if isinstance(clip, MeijiClip):
            info = self._info[clip.clip_info]
            events = self._events[clip.events] if clip.events is not None else None
        camera = CameraClip(
            clip, self._membership[clip_id], self._inventory, info, events
        )
        if isinstance(clip, MeijiClip) and clip.clip_info not in self._checked_axes:
            self._check_meiji_axes(clip, camera.rows)
            self._checked_axes.add(clip.clip_info)
        return camera

    def _check_meiji_axes(self, clip: MeijiClip, rows: tuple[FrameRecord, ...]) -> None:
        for other in self._cameras_by_clip[clip.clip_info]:
            if other.clip_id == clip.clip_id:
                continue
            other_rows = read_frames(other, self._inventory.read(other.annotation))
            check_frames(other, other_rows)
            rate = Fraction(clip.time_base) / Fraction(other.time_base)
            for row, other_row in zip(rows, other_rows, strict=True):
                if (row.pts - rows[0].pts) * rate.numerator != (
                    other_row.pts - other_rows[0].pts
                ) * rate.denominator:
                    raise ValueError(
                        f"{clip.clip_id} and {other.clip_id} frame {row.frame_index}: "
                        "Meiji camera presentation axes differ"
                    )

    def verify(self, *, workers: int = 1) -> None:
        """Rehash every file, including shard bytes, and validate every clip."""
        by_shard = {clip.shard: clip for clip in self.clips}

        def verify_file(name: str) -> None:
            clip = by_shard.get(name)
            if clip is None:
                self._inventory.verify_file(name)
            else:
                _, lengths = _load_image_index(clip, self._inventory)
                self._inventory.verify_file(name, jpeg_lengths=map(int, lengths))

        with ThreadPoolExecutor(max_workers=workers) as pool:
            for _ in pool.map(verify_file, self._inventory.entries):
                pass
        if self.source is None:
            for clip in self.clips:
                self.read_clip(clip.clip_id)
        else:
            self.check_videos()

    def check_videos(self) -> None:
        """Read every clip of an external dataset and check each video as the
        generator cut it (``external.check_videos``)."""
        if self.source is None:
            raise ValueError("Only external datasets record their source videos")

        def rows_of(clip: ExternalClip) -> tuple[ExternalFrame, ...]:
            return tuple(row for row in self.read_clip(clip.clip_id).rows if isinstance(row, ExternalFrame))

        check_videos(self.source, [clip for clip in self.clips if isinstance(clip, ExternalClip)], rows_of)


def _check_shared_clip(
    info: MeijiClipInfo, clips: list[MeijiClip], events: ClipEvents | None
) -> None:
    n_cameras = 4 if clips[0].recording_kind == "4cam" else 3
    camera_ids = tuple(f"cam{i}" for i in range(n_cameras))
    if tuple(camera.camera_id for camera in info.cameras) != camera_ids or (
        {clip.camera_id for clip in clips} != set(camera_ids) or len(clips) != n_cameras
    ):
        raise ValueError(f"{info.clip_id}: unexpected Meiji camera coverage")
    if info.global_end_sec <= info.global_start_sec:
        raise ValueError(f"{info.clip_id}: invalid global time range")
    for clip in clips:
        if (
            clip.clip_id != f"meiji/{info.clip_id}/{clip.camera_id}"
            or clip.frame_count != info.frame_count
            or clip.native_size != info.native_size
            or float(Fraction(clip.fps)) != info.fps
            or (clip.recording_kind, clip.events)
            != (clips[0].recording_kind, clips[0].events)
        ):
            raise ValueError(f"{clip.clip_id}: inconsistent shared clip information")
    for camera in info.cameras:
        relative_path(camera.source_path)
        if camera.source_frame_end - camera.source_frame_start + 1 != info.frame_count:
            raise ValueError(
                f"{info.clip_id}/{camera.camera_id}: incorrect camera source range"
            )
        box = camera.letterbox
        if box is not None and (
            box.pad_x + box.scaled_width > info.native_size[0]
            or box.pad_y + box.scaled_height > info.native_size[1]
        ):
            raise ValueError(
                f"{info.clip_id}/{camera.camera_id}: letterbox exceeds native size"
            )
    if events is not None and (
        events.clip_id != info.clip_id
        or events.num_frames != info.frame_count
        or events.fps != info.fps
        or events.media_sha256 != {clip.camera_id: clip.media_sha256 for clip in clips}
    ):
        raise ValueError(
            f"{info.clip_id}: event axis or media identity differs from the camera clips"
        )
