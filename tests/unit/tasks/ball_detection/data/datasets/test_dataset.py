"""Source facts, inventory integrity and frame coverage at the public boundary."""

from __future__ import annotations

import hashlib
import io
import json
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from src.tasks.ball_detection.data.datasets.contracts import (
    BallObservation,
    MeijiClip,
    MeijiClipInfo,
    MeijiFrame,
    TrackNetClip,
    TrackNetFrame,
    WebClip,
    WebFrame,
    clip_paths,
)
from src.tasks.ball_detection.data.datasets.events import ClipEvents
from src.tasks.ball_detection.data.datasets.reader import BallDataset
from src.tasks.ball_detection.data.datasets.writer import dataset_writer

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


def test_web_sample_preserves_order_and_empty_review(web_root: Path) -> None:
    dataset = BallDataset(web_root, "web")
    (metadata,) = dataset.split_clips("val")
    context, empty, outside = dataset.read_clip(metadata.clip_id)
    assert (
        context.dataset,
        context.recording_id,
        context.camera_id,
        context.split,
    ) == ("web", "source", None, "val")
    assert context.image_size == (13, 7)
    assert context.native_size == (26, 14)
    assert (context.pts, context.time_base, empty.pts) == (2, Fraction(1, 60), 8)
    assert (empty.source_frame_index, empty.source_pts, empty.source_time_base) == (
        72,
        112,
        Fraction(1, 120),
    )
    assert [point.track_id for point in context.balls] == ["b2", "b1"]
    assert context.balls[0].xy_image is None and context.balls[0].occluded
    assert context.balls[1].xy_image == (2.375, 3.25) and context.balls[
        1
    ].xy_native == (4.75, 6.5)
    assert not context.is_target and context.notes == "Context"
    assert (
        empty.balls,
        empty.notes,
        empty.reviewed,
        empty.break_before,
        empty.absence_reason,
    ) == ((), "", True, True, None)
    assert (
        outside.balls[0].xy_image is None and outside.absence_reason == "out_of_frame"
    )
    assert empty.image.offset == context.image.length
    assert empty.image.read_bgr().shape == (7, 13, 3)
    assert empty.image.read_bgr()[2, 8].tolist() == [79, 79, 79]


def test_tracknet_csv_preserves_zero_vs_blank_and_old_border(tmp_path: Path) -> None:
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
    dataset = BallDataset(root, "tracknet")
    assert (root / metadata.annotation).read_text().splitlines()[1].split(",") == [
        "0",
        "0",
        "0000.jpg",
        "0",
        "0",
        "0",
        "",
        "",
        "",
        "",
        "unlabeled",
    ]
    invisible, hit = dataset.read_clip(clip_id)
    assert (
        invisible.balls,
        invisible.absence_reason,
        invisible.notes,
        invisible.reviewed,
    ) == ((), "not_visible", None, None)
    assert (hit.pts, hit.time_base, hit.event) == (1, Fraction(1, 30), "hit")
    (ball,) = hit.balls
    assert (ball.xy_native, ball.xy_image, ball.reported_visibility) == (
        (13.0, 4.0),
        (12.0, 4.0),
        2,
    )


def test_meiji_4cam_retains_offscreen_coordinates_sync_and_events(
    tmp_path: Path,
) -> None:
    clip = "match_007/clip_001"
    prefix = f"recordings/{clip.replace('/', '/clips/')}"
    camera_ids = [f"cam{index}" for index in range(4)]
    cameras = {cam: _DIGEST for cam in camera_ids}
    info = MeijiClipInfo.model_validate(
        {
            "clip_id": clip,
            "frame_count": 1,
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
                    "source_frame_end": 19 + index,
                    "source_fps": 30.0,
                    "offset_sec": index / 3,
                    "letterbox": None,
                }
                for index, cam in enumerate(camera_ids)
            ],
        }
    )
    events = ClipEvents.model_validate(
        {
            "clip_id": clip,
            "created_by": "reviewer",
            "fps": 30.0,
            "num_frames": 1,
            "media_sha256": cameras,
            "player_hint_camera": "cam0",
            "notes": "",
            "unlabelable": [],
            "events": [
                {
                    "id": "e1",
                    "frame": 0,
                    "kind": "bounce",
                    "subtype": "bounce",
                    "frame_uncertainty": 0,
                    "status": "certain",
                    "cameras": camera_ids,
                    "evidence": "Bounce at 0.",
                    "source_event_id": "e1",
                    "review_source": "visual",
                    "old_kind": "bounce",
                    "old_subtype": None,
                    "old_in_point": True,
                }
            ],
            "excluded_events": [
                {
                    "id": "e2",
                    "frame": 0,
                    "reason": "Other court.",
                    "source_event_id": "e2",
                    "old_kind": "shot",
                    "old_subtype": None,
                }
            ],
            "point_outcome": {
                "created_by": "reviewer",
                "terminal_cause": "unknown",
                "serve_attempts": [],
                "serve_observations": [],
                "protocol": "review",
                "point_key": "p1",
                "match_point_key": "p1",
                "cause_detail": None,
                "undetermined_reason": "Insufficient evidence",
                "deciding_contact_event_id": None,
                "deciding_contact_side": None,
                "winner_side": 1,
                "winner_team": "A",
                "terminal_event_id": None,
                "terminal_frame": None,
                "terminal_time_s": None,
                "confidence": "low",
                "rationale": "",
                "evidence": {"cameras": [], "frames": []},
                "winner_consistency": "consistent",
            },
        }
    )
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
                frame_count=1,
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
            writer.encode_clip(header, [(row, _pixels(42))])
            records.append(header)
        writer.publish((header, "test") for header in records)
    dataset = BallDataset(root, "meiji")
    camera = dataset.read_clip("meiji/match_007/clip_001/cam2")
    sample = camera[0]
    (ball,) = sample.balls
    assert (ball.xy_native, ball.xy_image, ball.kind) == (
        (-1.5, 8.0),
        (-0.75, 4.0),
        "estimated",
    )
    assert (ball.reported_visibility, ball.confidence, sample.absence_reason) == (
        "out_of_frame",
        0.27,
        None,
    )
    assert (
        sample.pts,
        sample.annotation_pts,
        sample.annotation_time_seconds,
        sample.break_before,
    ) == (1001, None, 0.0, None)
    assert (sample.source_frame_index, sample.camera_id, sample.split) == (
        21,
        "cam2",
        "test",
    )
    assert camera.info is not None and camera.info.cameras[2].offset_sec == 2 / 3
    assert [event.kind for event in sample.events] == ["bounce"]
    assert (
        camera.events is not None
        and camera.events.excluded_events[0].reason == "Other court."
    )


def test_digest_uses_relative_canonical_hash_list_and_catches_mutation(
    web_root: Path,
) -> None:
    dataset = BallDataset(web_root, "web")
    manifest = json.loads((web_root / "hashes.json").read_text())
    expected = [
        [
            path.relative_to(web_root).as_posix(),
            path.stat().st_size,
            hashlib.sha256(path.read_bytes()).hexdigest(),
        ]
        for path in sorted(web_root.rglob("*"))
        if path.is_file() and path.name != "hashes.json"
    ]
    digest = hashlib.sha256(
        json.dumps(expected, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()
    assert manifest == {"digest": digest, "files": expected}
    assert dataset.digest == digest
    dataset.verify()
    clip = dataset.read_clip(dataset.clips[0].clip_id)
    image = clip[0].image
    body = image.path.read_bytes()
    image.path.write_bytes(body[:10] + bytes([body[10] ^ 1]) + body[11:])
    with pytest.raises(ValueError, match="shard changed"):
        image.read_jpeg()
    reopened = BallDataset(web_root, "web", expected_digest=digest)
    with pytest.raises(ValueError, match="SHA-256"):
        reopened.verify()
    with pytest.raises(ValueError, match="expected digest"):
        BallDataset(web_root, "web", expected_digest="0" * 64)


@pytest.mark.parametrize(
    "fault,diagnostic",
    [
        ("missing", "file set mismatch"),
        ("extra", "file set mismatch"),
        ("length", "file length"),
    ],
)
def test_open_rejects_wrong_inventory(
    web_root: Path, fault: str, diagnostic: str
) -> None:
    shard = next((web_root / "shards").glob("*.bin"))
    if fault == "missing":
        shard.unlink()
    elif fault == "extra":
        (web_root / "extra.txt").touch()
    else:
        with shard.open("ab") as stream:
            stream.write(b"x")
    with pytest.raises(ValueError, match=diagnostic):
        BallDataset(web_root, "web")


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


@pytest.mark.parametrize(
    "fault,diagnostic",
    [
        ("missing_frame", "2 annotation rows"),
        ("duplicate_frame", "Missing, duplicate"),
        ("point", "outside the stored"),
        ("unknown_field", "Extra inputs are not permitted"),
        ("duplicate_key", "Duplicate JSON key"),
    ],
)
def test_web_reader_rejects_invalid_annotations_even_with_valid_hashes(
    web_root: Path, fault: str, diagnostic: str
) -> None:
    annotation = next((web_root / "annotations").glob("*.jsonl"))
    raw = annotation.read_bytes().splitlines()
    rows = [json.loads(row) for row in raw]
    if fault == "missing_frame":
        rows.pop(1)
    elif fault == "duplicate_frame":
        rows[1]["frame_index"] = 0
    elif fault == "point":
        rows[0]["balls"][1]["xy_image"][0] = 13.0
    elif fault == "unknown_field":
        rows[0]["teacher_heatmap"] = 1
    data = b"\n".join(json.dumps(row).encode() for row in rows) + b"\n"
    if fault == "duplicate_key":
        data = data.replace(
            b'"frame_index": 0', b'"frame_index": 0, "frame_index": 0', 1
        )
    annotation.write_bytes(data)
    _seal_fixture_change(web_root, annotation)
    with pytest.raises(ValueError, match=diagnostic):
        BallDataset(web_root, "web").read_clip("chat_annotation/source__prepared")


@pytest.mark.parametrize(
    "fault,diagnostic",
    [
        ("gap", "contiguous"),
        ("offset_type", "little-endian"),
        ("unknown_column", "exactly offset and length"),
    ],
)
def test_reader_rejects_image_index_errors(
    web_root: Path, fault: str, diagnostic: str
) -> None:
    path = next((web_root / "shards").glob("*.npz"))
    with np.load(path, allow_pickle=False) as data:
        arrays = dict(data)
    if fault == "gap":
        arrays["offset"][1] += 1
    elif fault == "offset_type":
        arrays["offset"] = arrays["offset"].astype(">i8")
    else:
        arrays["frame_index"] = np.arange(3)
    output = io.BytesIO()
    np.savez(output, **arrays)
    path.write_bytes(output.getvalue())
    _seal_fixture_change(web_root, path)
    with pytest.raises(ValueError, match=diagnostic):
        BallDataset(web_root, "web").read_clip("chat_annotation/source__prepared")


def test_writer_failure_cannot_publish_partial_root(
    tmp_path: Path, web_root: Path
) -> None:
    destination = tmp_path / "incomplete"
    dataset = BallDataset(web_root, "web")
    with (
        pytest.raises(ValueError, match="expected BGR"),
        dataset_writer(destination, "web") as writer,
    ):
        clip = dataset.read_clip(dataset.clips[0].clip_id)
        writer.encode_clip(
            clip.metadata, [(clip.rows[0], np.zeros((4, 8, 3), dtype=np.uint8))]
        )
    assert not destination.exists()
    assert not list(tmp_path.glob(".web-*"))
    with pytest.raises(FileExistsError), dataset_writer(web_root, "web"):
        pytest.fail("Should fail before starting a stage")
