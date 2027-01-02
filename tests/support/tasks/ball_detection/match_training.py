"""A small match_001 with images, long enough for one training pack per view."""

from __future__ import annotations

import json
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np

from src.tasks.ball_detection.data.datasets.contracts import (
    BallObservation,
    Camera,
    MeijiClip,
    MeijiClipInfo,
    MeijiFrame,
    Split,
    clip_paths,
    resize_by_endpoints,
)
from src.tasks.ball_detection.data.datasets.events import ClipEvents
from src.tasks.ball_detection.data.datasets.writer import dataset_writer
from src.tasks.ball_detection.evaluation.top_point.cases import Pins
from tests.support.tasks.ball_detection.meiji import match_events

NATIVE, STORED = (1920, 1080), (64, 36)
FRAMES = 160
FPS = 60000 / 1001
CAMERAS = tuple(f"cam{i}" for i in range(4))
CLIPS: tuple[tuple[str, Split], ...] = (("clip_000", "train"), ("clip_002", "val"), ("clip_009", "test"))
# Every second frame, then odd ones: the real 30 Hz axis shifts the same way after 8.4 s.
TABLE_FRAMES = [*range(0, 71, 2), *range(71, FRAMES, 2)]
ESTIMATED = (10, 33, 101)
OUTSIDE = 20
TAUGHT_FRAMES = [frame for frame in TABLE_FRAMES if frame not in (10, 101, OUTSIDE)]


@dataclass(frozen=True)
class TrainingMatch:
    dataset: Path
    timeline: Path
    pins: Pins


def ball(camera: int, frame: int) -> tuple[float, float]:
    """Native position. Every camera and frame has its own."""
    return 400.0 + 120 * camera + 5 * frame, 300.0 + 2 * frame


def _row(camera: int, index: int) -> MeijiFrame:
    native = (-30.0, 500.0) if index == OUTSIDE else ball(camera, index)
    point = BallObservation(
        track_id=None, kind="estimated" if index in ESTIMATED else "observed",
        xy_image=resize_by_endpoints(native, NATIVE, STORED), xy_native=native, occluded=None,
        reported_visibility=None, support_frames=None, confidence=None,
    )
    return MeijiFrame(
        frame_index=index, pts=1001 * index, point=point, annotation_pts=None, time_seconds=None,
        notes=None, break_before=None, segment_id=None, coordinate_source=None, normalized_xy=None,
        review_decision=None, image_score=None, occlusion_estimation=None,
    )


def _image(camera: int, index: int) -> np.ndarray:
    """BGR, with a bright ball at the annotated position."""
    image: np.ndarray = np.empty((STORED[1], STORED[0], 3), dtype=np.uint8)
    image[:] = (20, 40 + index % 100, 90)
    column, row = (round(value / 30) for value in ball(camera, index))
    image[row - 2:row + 3, column - 2:column + 3] = (60, 250, 240)
    return image


def _video(path: Path, camera: int) -> str:
    """The images of one view as a video; return its SHA-256."""
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"mp4v"), FPS, STORED)
    assert writer.isOpened()
    for index in range(FRAMES):
        writer.write(_image(camera, index))
    writer.release()
    return sha256(path.read_bytes()).hexdigest()


def _info(clip: str) -> MeijiClipInfo:
    cameras = tuple(
        Camera(camera_id=camera, source_path=f"{camera}.mp4", source_frame_start=0,
               source_frame_end=FRAMES - 1, source_fps=FPS, offset_sec=0.0, letterbox=None)
        for camera in CAMERAS
    )
    return MeijiClipInfo(
        clip_id=f"match_001/{clip}", frame_count=FRAMES, native_size=NATIVE, fps=FPS,
        global_start_sec=0.0, global_end_sec=3.0, sync_source="test", sync_sha256=None,
        clip_sha256="a" * 64, events_sha256=None, split_sha256=None, exported_at="now", cameras=cameras,
    )


def _seal(dataset: Path) -> None:
    """Replace every test file with other bytes of the same size: any read fails its hash."""
    sealed = [path for path in dataset.rglob("*") if path.is_file() and "clip_009" in str(path)]
    assert len(sealed) == 2 + 3 * len(CAMERAS)
    for path in sealed:
        path.write_bytes(b"?" * path.stat().st_size)


def training_match(
    root: Path, *, clips: tuple[tuple[str, Split], ...] = CLIPS, videos: Path | None = None
) -> TrainingMatch:
    """``videos`` also receives ``<clip>/media/<camera>.mp4`` of the val views."""
    dataset, timeline = root / "ball_detection/meiji", root / "inputs"
    dataset.parent.mkdir(parents=True)
    timeline.mkdir()
    records: list[tuple[MeijiClip, Split]] = []
    tables = []
    with dataset_writer(dataset, "meiji") as writer:
        for clip, split in clips:
            folder = f"recordings/match_001/clips/{clip}"
            media = {
                camera: sha256(f"{clip}/{camera}".encode()).hexdigest() if videos is None or split != "val"
                else _video(videos / clip / "media" / f"{camera}.mp4", number)
                for number, camera in enumerate(CAMERAS)
            }
            events = match_events(f"match_001/{clip}", FPS, media) | dict(num_frames=FRAMES)
            writer.sidecar(f"{folder}/clip.json", _info(clip))
            writer.sidecar(f"{folder}/events.json", ClipEvents.model_validate(events))
            for number, camera in enumerate(CAMERAS):
                clip_id = f"meiji/match_001/{clip}/{camera}"
                shard, index = clip_paths(clip_id)
                metadata = MeijiClip(
                    dataset="meiji", clip_id=clip_id, recording_id="match_001", camera_id=camera,
                    frame_count=FRAMES, image_size=STORED, native_size=NATIVE, fps="60000/1001",
                    time_base="1/60000", shard=shard, image_index=index,
                    annotation=f"{folder}/{camera}.jsonl", annotation_sha256="a" * 64,
                    media_sha256=media[camera], recording_kind="4cam", clip_info=f"{folder}/clip.json",
                    events=f"{folder}/events.json", created_by="test", reviewed_at=None,
                    review_sha256=None, annotation_notes=None, track_scope=None,
                )
                writer.encode_clip(metadata, ((_row(number, i), _image(number, i)) for i in range(FRAMES)))
                records.append((metadata, split))
                if split == "test":
                    continue
                name = f"{clip}-{camera}.npz"
                np.savez(
                    timeline / name, frame=np.array(TABLE_FRAMES, np.int32),
                    pts=np.array(TABLE_FRAMES, np.int64) * 1001, num_frames=np.array(FRAMES, np.int32),
                )
                tables.append(dict(
                    clip=clip, camera=camera, split=split, file=name, frames=len(TABLE_FRAMES),
                    sha256=sha256((timeline / name).read_bytes()).hexdigest(),
                ))
        writer.publish(records)
    _seal(dataset)
    manifest = timeline / "manifest.json"
    manifest.write_text(json.dumps(dict(examples=tables)))
    pins = Pins(
        dataset_digest=json.loads((dataset / "hashes.json").read_text())["digest"],
        timeline_sha256=sha256(manifest.read_bytes()).hexdigest(),
        teacher_sha256="0" * 64, audit_sha256="0" * 64,
        views=(sum(row["split"] == "train" for row in tables), sum(row["split"] == "val" for row in tables)),
    )
    return TrainingMatch(dataset, timeline, pins)
