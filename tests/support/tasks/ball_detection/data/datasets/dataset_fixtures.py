from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.tasks.ball_detection.data.datasets.contracts import (
    BallObservation,
    MeijiClip,
    MeijiClipInfo,
    MeijiFrame,
    Split,
    TrackNetClip,
    TrackNetFrame,
    WebClip,
    WebFrame,
    clip_paths,
)
from src.tasks.ball_detection.data.datasets.events import ClipEvents
from src.tasks.ball_detection.data.datasets.reader import BallDataset
from src.tasks.ball_detection.data.datasets.writer import dataset_writer
from tests.support.tasks.ball_detection.meiji import match_events
from tests.support.tasks.ball_detection.revision import fixed_revision as fixed_revision

_DIGEST = "a" * 64


_SIZE = (13, 7)


def _pixels(value: int) -> np.ndarray:
    return np.full((_SIZE[1], _SIZE[0], 3), value, dtype=np.uint8)


def _point(kind: str, **facts: object) -> BallObservation:
    point: BallObservation = BallObservation.model_validate(
        {
            "track_id": "b1",
            "kind": kind,
            "xy_image": None,
            "xy_native": None,
            "occluded": False,
            "reported_visibility": kind,
            "support_frames": None,
            "confidence": None,
            **facts,
        }
    )
    return point


@pytest.fixture
def web_root(tmp_path: Path) -> Path:
    clip_id = "chat_annotation/source__prepared"
    shard, index = clip_paths(clip_id)
    metadata = WebClip(
        dataset="web",
        clip_id=clip_id,
        recording_id="source",
        frame_count=3,
        image_size=_SIZE,
        native_size=(26, 14),
        fps="30",
        time_base="1/60",
        shard=shard,
        image_index=index,
        annotation="annotations/source__prepared.jsonl",
        annotation_sha256=_DIGEST,
        media_sha256=_DIGEST,
        title="Title",
        annotation_status="completed",
        annotation_issues=(),
        source_media_sha256=_DIGEST,
        source_time_base="1/120",
    )
    observed = _point(
        "observed",
        xy_image=(2.375, 3.25),
        xy_native=(4.75, 6.5),
        reported_visibility="visible",
    )
    unresolved = _point(
        "unresolved", track_id="b2", occluded=True, reported_visibility="occluded"
    )
    rows = [
        WebFrame(
            frame_index=0,
            pts=2,
            source_frame_index=71,
            source_pts=100,
            is_target=False,
            reviewed=True,
            notes="Context",
            break_before=False,
            balls=(unresolved, observed),
        ),
        WebFrame(
            frame_index=1,
            pts=8,
            source_frame_index=72,
            source_pts=112,
            is_target=True,
            reviewed=True,
            notes="",
            break_before=True,
            balls=(),
        ),
        WebFrame(
            frame_index=2,
            pts=13,
            source_frame_index=73,
            source_pts=122,
            is_target=True,
            reviewed=True,
            notes="",
            break_before=False,
            balls=(_point("out_of_frame"),),
        ),
    ]
    destination = tmp_path / "web"
    with dataset_writer(destination, "web") as writer:
        writer.encode_clip(
            metadata,
            (
                (row, _pixels(color))
                for row, color in zip(rows, (31, 79, 127), strict=True)
            ),
        )
        writer.publish([(metadata, "val")])
    return destination


@pytest.fixture
def tracknet_root(tmp_path: Path) -> Path:
    clip_id = "tracknet/game1/Clip7"
    shard, index = clip_paths(clip_id)
    metadata = TrackNetClip(
        dataset="tracknet",
        clip_id=clip_id,
        recording_id="game1",
        frame_count=2,
        image_size=_SIZE,
        native_size=_SIZE,
        fps="30",
        time_base="1/30",
        shard=shard,
        image_index=index,
        annotation="annotations/game1/Clip7.csv",
        annotation_sha256=_DIGEST,
        media_sha256=_DIGEST,
        original_annotation_available=True,
        pts_source="nominal_fps",
    )
    rows = (
        TrackNetFrame(
            frame_index=0,
            pts=0,
            filename="0000.jpg",
            visibility=0,
            raw_x=0,
            raw_y=0,
            raw_status=None,
            kind=None,
            stored_x=None,
            stored_y=None,
            event="unlabeled",
        ),
        TrackNetFrame(
            frame_index=1,
            pts=1,
            filename="0001.jpg",
            visibility=2,
            raw_x=13,
            raw_y=4,
            raw_status=1,
            kind="observed",
            stored_x=12.0,
            stored_y=4.0,
            event="hit",
        ),
    )
    root = tmp_path / "tracknet"
    with dataset_writer(root, "tracknet") as writer:
        writer.encode_clip(metadata, ((row, _pixels(42)) for row in rows))
        writer.publish([(metadata, "train")])
    return root


@pytest.fixture
def meiji_4cam_root(tmp_path: Path) -> Path:
    clip = "match_007/clip_001"
    prefix = f"recordings/{clip.replace('/', '/clips/')}"
    camera_ids = [f"cam{index}" for index in range(4)]
    cameras = {cam: _DIGEST for cam in camera_ids}
    info = MeijiClipInfo.model_validate(
        {
            "clip_id": clip,
            "frame_count": 2,
            "native_size": (25, 13),
            "fps": 30.0,
            "global_start_sec": 12.0,
            "global_end_sec": 12.1,
            "sync_source": "human",
            "sync_sha256": _DIGEST,
            "clip_sha256": _DIGEST,
            "events_sha256": _DIGEST,
            "split_sha256": _DIGEST,
            "exported_at": "2026-12-12",
            "cameras": [
                {
                    "camera_id": cam,
                    "source_path": f"raw/{cam}.mp4",
                    "source_frame_start": 19 + index,
                    "source_frame_end": 20 + index,
                    "source_fps": 30.0,
                    "offset_sec": index / 3,
                    "letterbox": None,
                }
                for index, cam in enumerate(camera_ids)
            ],
        }
    )
    events = ClipEvents.model_validate(match_events(clip, 30.0, cameras))
    row = MeijiFrame(
        frame_index=0,
        pts=1001,
        annotation_pts=None,
        time_seconds=0.0,
        notes=None,
        break_before=None,
        segment_id=None,
        coordinate_source=None,
        normalized_xy=None,
        review_decision=None,
        image_score=None,
        occlusion_estimation=None,
        point=_point(
            "estimated",
            track_id=None,
            xy_image=(-0.75, 4.0),
            xy_native=(-1.5, 8.0),
            occluded=None,
            reported_visibility="out_of_frame",
            confidence=0.27,
        ),
    )
    records: list[MeijiClip] = []
    root = tmp_path / "meiji"
    with dataset_writer(root, "meiji") as writer:
        writer.sidecar(f"{prefix}/clip.json", info)
        writer.sidecar(f"{prefix}/events.json", events)
        for cam in camera_ids:
            clip_id = f"meiji/{clip}/{cam}"
            shard, index = clip_paths(clip_id)
            header = MeijiClip(
                dataset="meiji",
                clip_id=clip_id,
                recording_id="match_007",
                camera_id=cam,
                frame_count=2,
                image_size=_SIZE,
                native_size=(25, 13),
                fps="30",
                time_base="1/60000",
                shard=shard,
                image_index=index,
                annotation=f"{prefix}/{cam}.jsonl",
                annotation_sha256=_DIGEST,
                media_sha256=_DIGEST,
                recording_kind="4cam",
                clip_info=f"{prefix}/clip.json",
                events=f"{prefix}/events.json",
                created_by="external_ai",
                reviewed_at=None,
                review_sha256=None,
                annotation_notes=None,
                track_scope=None,
            )
            following = row.model_copy(
                update={"frame_index": 1, "pts": 3001, "time_seconds": 1 / 30}
            )
            writer.encode_clip(header, [(row, _pixels(42)), (following, _pixels(43))])
            records.append(header)
        writer.publish((header, "test") for header in records)
    return root


@pytest.fixture
def meiji_3cam_root(meiji_4cam_root: Path, tmp_path: Path) -> Path:
    example = BallDataset(meiji_4cam_root, "meiji")
    camera = example.read_clip(example.clips[0].clip_id)
    assert camera.info is not None
    info = camera.info.model_copy(
        update={
            "frame_count": 4,
            "events_sha256": None,
            "cameras": tuple(
                source.model_copy(
                    update={"source_frame_end": source.source_frame_start + 3}
                )
                for source in camera.info.cameras[:3]
            ),
        }
    )
    root = tmp_path / "3cam"
    records: list[tuple[MeijiClip, Split]] = []
    with dataset_writer(root, "meiji") as writer:
        for original in example.clips[:3]:
            assert isinstance(original, MeijiClip)
            clip = original.model_copy(
                update={"recording_kind": "3cam", "events": None, "frame_count": 4}
            )
            observed = _point(
                "observed",
                xy_native=(5.0, 5.0),
                xy_image=(float(np.float32(2.6)), float(np.float32(2.6))),
                reported_visibility="visible",
            )
            points = (
                observed,
                observed.model_copy(
                    update={
                        "kind": "interpolated",
                        "reported_visibility": "not_independently_visible",
                        "support_frames": (0, 2),
                    }
                ),
                observed,
                _point("unresolved", reported_visibility="unknown"),
            )
            rows = [
                MeijiFrame.model_validate(
                    {
                        **camera.rows[0].model_dump(),
                        "frame_index": i,
                        "pts": i * 2000,
                        "annotation_pts": i * 2000,
                        "time_seconds": i / 30,
                        "point": point,
                        "normalized_xy": (5 / 25, 5 / 13) if i < 3 else None,
                        "break_before": i == 0,
                        "segment_id": 0,
                    }
                )
                for i, point in enumerate(points)
            ]
            writer.encode_clip(clip, ((row, _pixels(42)) for row in rows))
            records.append((clip, "val"))
        writer.sidecar(clip.clip_info, info)
        writer.publish(records)
    return root


def _seal_fixture_change(root: Path, changed: Path) -> None:
    path = root / "hashes.json"
    manifest = json.loads(path.read_bytes())
    for entry in manifest["files"]:
        if entry[0] == changed.relative_to(root).as_posix():
            entry[1:] = [
                changed.stat().st_size,
                hashlib.sha256(changed.read_bytes()).hexdigest(),
            ]
    manifest["digest"] = hashlib.sha256(
        json.dumps(manifest["files"], separators=(",", ":")).encode()
    ).hexdigest()
    path.write_text(json.dumps(manifest))


def _rewrite_jsonl(root: Path, path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    _seal_fixture_change(root, path)
