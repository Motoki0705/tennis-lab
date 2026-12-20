"""Source facts, inventory integrity and frame coverage at the public boundary."""

from __future__ import annotations

import csv
import hashlib
import io
import json
from fractions import Fraction
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from pydantic import TypeAdapter

from src.tasks.ball_detection.data.datasets.contracts import (
    BallObservation,
    LatteMvFrame,
    MeijiClip,
    MeijiClipInfo,
    MeijiFrame,
    ReportedVisibility,
    Split,
    TrackNetClip,
    TrackNetFrame,
    TtaFrame,
    TthqFrame,
    WebClip,
    WebFrame,
    YoloBox,
    clip_paths,
)
from src.tasks.ball_detection.data.datasets.events import (
    ClipEvents,
    ServeAttempt,
    Sides,
)
from src.tasks.ball_detection.data.datasets.reader import BallDataset, decode_bgr
from src.tasks.ball_detection.data.datasets.writer import dataset_writer
from tests.support.tasks.ball_detection.meiji import match_events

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
    assert context.events is None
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


def test_tracknet_csv_preserves_zero_vs_blank_and_old_border(
    tracknet_root: Path,
) -> None:
    dataset = BallDataset(tracknet_root, "tracknet")
    (metadata,) = dataset.clips
    assert (tracknet_root / metadata.annotation).read_text().splitlines()[1].split(
        ","
    ) == [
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
    invisible, hit = dataset.read_clip(metadata.clip_id)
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


@pytest.mark.parametrize("frame,event", [(0, "hit"), (0, "bounce"), (1, "unlabeled")])
def test_tracknet_without_original_rejects_inconsistent_event(
    tracknet_root: Path, frame: int, event: str
) -> None:
    root = tracknet_root
    clip_path = root / "clips.jsonl"
    header = json.loads(clip_path.read_bytes())
    header["original_annotation_available"] = False
    clip_path.write_text(json.dumps(header) + "\n")
    _seal_fixture_change(root, clip_path)
    annotation = root / header["annotation"]
    with annotation.open(newline="") as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
    for row in rows:
        row.update(dict.fromkeys(("visibility", "raw_x", "raw_y", "raw_status"), ""))
    with annotation.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    _seal_fixture_change(root, annotation)
    dataset = BallDataset(root, "tracknet")
    assert dataset.read_clip(header["clip_id"])[1].balls[0].xy_native is None
    rows[frame]["event"] = event
    with annotation.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    _seal_fixture_change(root, annotation)
    with pytest.raises(
        ValueError, match="TrackNet point presence disagrees with event"
    ):
        BallDataset(root, "tracknet").read_clip(header["clip_id"])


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


def test_meiji_4cam_retains_offscreen_coordinates_sync_and_events(
    meiji_4cam_root: Path,
) -> None:
    dataset = BallDataset(meiji_4cam_root, "meiji")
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
    assert sample.events is not None
    assert [event.kind for event in sample.events] == ["bounce"]
    assert camera[1].events == ()
    assert camera.events is not None
    unrecorded, empty = camera.events.excluded_events
    assert unrecorded.reason == "Other court." and unrecorded.cameras_checked is None
    assert empty.cameras_checked == ()


@pytest.mark.parametrize(
    "fault,diagnostic",
    [
        ("fps", "inconsistent shared clip information"),
        ("pts", "declared time and decoded elapsed time differ"),
        ("camera_axis", "camera presentation axes differ"),
        ("visibility", "Meiji 4cam reported visibility"),
        ("support", "support must be unique"),
    ],
)
def test_meiji_4cam_rejects_inconsistent_facts(
    meiji_4cam_root: Path, fault: str, diagnostic: str
) -> None:
    root = meiji_4cam_root
    path = root / "clips.jsonl"
    headers = [json.loads(line) for line in path.read_bytes().splitlines()]
    cam0, cam1 = headers[:2]
    if fault == "fps":
        cam0["fps"] = "29"
        _rewrite_jsonl(root, path, headers)
    else:
        path = root / cam0["annotation"]
        rows = [json.loads(line) for line in path.read_bytes().splitlines()]
        if fault in ("pts", "camera_axis"):
            rows[1]["pts"] = 3500
            if fault == "camera_axis":
                rows[1]["time_seconds"] = (3500 - 1001) / 60000
        elif fault == "visibility":
            rows[1]["point"]["reported_visibility"] = 3
        else:
            rows[1]["point"]["support_frames"] = [0, 0]
        _rewrite_jsonl(root, path, rows)
    with pytest.raises(ValueError, match=diagnostic):
        dataset = BallDataset(root, "meiji")
        dataset.read_clip(
            cam1["clip_id"] if fault == "camera_axis" else cam0["clip_id"]
        )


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


def test_meiji_3cam_events_were_not_recorded(meiji_3cam_root: Path) -> None:
    dataset = BallDataset(meiji_3cam_root, "meiji")
    assert dataset.read_clip(dataset.clips[0].clip_id)[0].events is None


@pytest.mark.parametrize(
    "fault,diagnostic",
    [
        ("stored", "disagrees with the native point"),
        ("normalized", "normalized and native"),
        ("unresolved", "normalized and native"),
        ("support", "endpoints must bracket"),
    ],
)
def test_meiji_3cam_rejects_invalid_original_evidence(
    meiji_3cam_root: Path, fault: str, diagnostic: str
) -> None:
    root = meiji_3cam_root
    header = json.loads((root / "clips.jsonl").read_bytes().splitlines()[0])
    path = root / header["annotation"]
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    if fault == "stored":
        rows[0]["point"]["xy_image"] = [0.0, 0.0]
    elif fault == "normalized":
        rows[0]["normalized_xy"] = [0.0, 0.0]
    elif fault == "unresolved":
        rows[3]["normalized_xy"] = [2.0, -1.0]
    else:
        rows[1]["point"]["support_frames"] = [1]
    _rewrite_jsonl(root, path, rows)
    with pytest.raises(ValueError, match=diagnostic):
        BallDataset(root, "meiji").read_clip(header["clip_id"])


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


def _rewrite_jsonl(root: Path, path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    _seal_fixture_change(root, path)


@pytest.mark.parametrize(
    "fault,diagnostic",
    [
        ("missing_frame", "2 annotation rows"),
        ("duplicate_frame", "Missing, duplicate"),
        ("point", "outside the stored"),
        ("wrong_stored_point", "disagrees with the native point"),
        ("unobserved_endpoint", "directly observed"),
        ("crossed_boundary", "crosses a boundary"),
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
    elif fault == "wrong_stored_point":
        rows[0]["balls"][1]["xy_image"] = [0.0, 0.0]
    elif fault in ("unobserved_endpoint", "crossed_boundary"):
        observed = rows[0]["balls"][1]
        rows[1]["balls"] = [
            {
                **observed,
                "kind": "interpolated",
                "reported_visibility": "interpolated",
                "support_frames": [0, 2],
            }
        ]
        if fault == "unobserved_endpoint":
            rows[1]["break_before"] = False
        else:
            rows[2]["balls"] = [observed]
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


@pytest.mark.parametrize("changes", [{"frame_count": 2}, {"media_sha256": "b" * 64}])
def test_publish_rejects_replacement_clip_metadata(
    tmp_path: Path, web_root: Path, changes: dict[str, object]
) -> None:
    destination = tmp_path / "replacement"
    dataset = BallDataset(web_root, "web")
    clip = dataset.read_clip(dataset.clips[0].clip_id)
    with dataset_writer(destination, "web") as writer:
        writer.encode_clip(clip.metadata, ((row, _pixels(42)) for row in clip.rows))
        with pytest.raises(ValueError, match="written clip metadata"):
            writer.publish([(clip.metadata.model_copy(update=changes), "val")])
        assert not destination.exists()
        writer.publish([(clip.metadata, "val")])
    assert len(BallDataset(destination, "web").read_clip(clip.metadata.clip_id)) == 3


def test_rejects_multiple_jpegs_in_one_range(tmp_path: Path, web_root: Path) -> None:
    dataset = BallDataset(web_root, "web")
    clip = dataset.read_clip(dataset.clips[0].clip_id)
    jpegs = [sample.image.read_jpeg() for sample in clip]
    ranges = [jpegs[0] + jpegs[1], jpegs[1], jpegs[2]]
    offsets = np.array(
        [0, len(ranges[0]), len(ranges[0]) + len(ranges[1])], dtype="<i8"
    )
    lengths = np.array([len(payload) for payload in ranges], dtype="<i8")
    shard = web_root / clip.metadata.shard
    shard.write_bytes(b"".join(ranges))
    assert np.array_equal(
        cv2.imdecode(np.frombuffer(ranges[0], np.uint8), 1), _pixels(31)
    )
    with (
        dataset_writer(tmp_path / "relinked", "web") as writer,
        pytest.raises(ValueError, match="one complete JPEG"),
    ):
        writer.link_clip(clip.metadata, clip.rows, shard, offsets, lengths)
    assert not (tmp_path / "relinked").exists()
    index = web_root / clip.metadata.image_index
    np.savez(index, offset=offsets, length=lengths)
    for changed in (shard, index):
        _seal_fixture_change(web_root, changed)
    reopened = BallDataset(web_root, "web")
    image = reopened.read_clip(clip.metadata.clip_id)[0].image
    with pytest.raises(ValueError, match="one complete JPEG"):
        image.read_jpeg()
    with pytest.raises(ValueError, match="one complete JPEG"):
        image.read_bgr()
    with pytest.raises(ValueError, match="one complete JPEG"):
        reopened.verify()


def test_jpeg_accepts_progressive_scans_and_embedded_thumbnail() -> None:
    ok, image = cv2.imencode(".jpg", _pixels(31), [cv2.IMWRITE_JPEG_PROGRESSIVE, 1])
    assert ok
    jpg = image.tobytes()
    app = b"\xff\xe1" + (len(jpg) + 2).to_bytes(2, "big") + jpg
    assert np.array_equal(decode_bgr(jpg[:2] + app + jpg[2:], _SIZE), _pixels(31))


def test_4cam_selection_uses_sync_split_and_excludes_offscreen_reports(
    meiji_4cam_root: Path,
) -> None:
    from src.tasks.ball_detection.data.selection import (
        DatasetSpec,
        Selection,
        TrainingInputs,
    )
    from src.tasks.ball_detection.data.teacher import teacher

    spec = DatasetSpec(name="meiji", root=meiji_4cam_root.name, recording_kinds=["4cam"],
                       recording_ids=["match_007"])
    inputs = TrainingInputs(Selection(datasets=[spec], teacher="observed_only", source_weights=None),
                            meiji_4cam_root.parent.joinpath)
    assert [c.split for c in inputs.clips.values()] == ["test"]*4
    for key, selected in inputs.clips.items():
        assert selected.endpoints
        sample = inputs.read_clip(key)[0]
        result = teacher(sample, entry="temporal", policy=inputs.selection.teacher, endpoints=selected.endpoints,
                         pseudo_labels=selected.pseudo_labels)
        assert result.heatmap == "masked" and result.heatmap_weight == result.position_weight == 0


def test_4cam_endpoints_produce_positive_heatmaps_and_round_trip(meiji_4cam_root: Path) -> None:
    from hydra import compose, initialize_config_dir

    from src.tasks.ball_detection.data.augmentation.spatial import (
        BallDetectionAugmentation,
    )
    from src.tasks.ball_detection.data.datamodule import BallDataModule
    from src.tasks.ball_detection.visualization.preview.dataset import PreviewDataset
    from src.utils.paths import PROJECT_ROOT
    from tests.support.tasks.ball_detection.training_data import training_config

    root = meiji_4cam_root
    clip = BallDataset(root, "meiji").clips[0]
    path = root / clip.annotation
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    points = [(12.0, 6.0), (11.875, 5.9375)]
    for row, (x, y) in zip(rows, points, strict=True):
        row["point"].update(kind="observed", reported_visibility="visible",
                            xy_image=[x, y], xy_native=[2 * x, 2 * y])
    _rewrite_jsonl(root, path, rows)
    cfg = training_config(root.parent, names=("meiji",))
    cfg.data.datasets[0].root = root.name
    cfg.data.image_size = [4, 8]
    cfg.data.heatmap_size = [4, 8]
    cfg.data.sigma_ratio = 0.2
    module = BallDataModule(cfg)
    sample = module.create_dataset("test", augmentation=None)[0]
    assert sample["supervised"].all() and sample["visibility"][:, 0].all()
    assert (sample["heatmaps"][:, -1, -1] > 0.9).all()
    np.testing.assert_allclose(sample["coords"][:, 0], points)
    np.testing.assert_allclose(sample["candidate_reference"]["xy"], points)
    cfg.data.augmentation.horizontal_flip.enabled = True
    cfg.data.augmentation.horizontal_flip.prob = 1.0
    flip = BallDetectionAugmentation(cfg.data.augmentation)
    flipped = module.create_dataset("test", augmentation=flip)[0]
    np.testing.assert_allclose(flipped["coords"][:, 0], [(0., 6.), (0.125, 5.9375)])
    assert (flipped["heatmaps"][:, -1, 0] > 0.9).all()

    with initialize_config_dir(
        config_dir=str(PROJECT_ROOT / "src/tasks/ball_detection/configs"), version_base="1.3"
    ):
        preview = compose("preview_augmentation", overrides=[
            f"paths.data_root={root.parent}", "preview.dataset_dir=meiji", "preview.split=test",
            "model.num_frames=2", "data.image_size=[4,8]", "data.heatmap_size=[4,8]",
            "data.sigma_ratio=0.2",
        ])
    displayed = PreviewDataset(preview, augmentation=flip)[0]
    np.testing.assert_allclose(displayed["coords"][:, 0], [(0., 6.), (0.125, 5.9375)])
    np.testing.assert_allclose(displayed["heatmaps"], flipped["heatmaps"])
    reference = displayed["candidate_reference"]
    np.testing.assert_allclose(reference["xy"], points)
    assert reference["source_scale"].item() == reference["source_scale_y"].item() == 0.5


def test_meiji_holdout_scores_estimates_only_in_diagnostics(meiji_3cam_root: Path) -> None:
    from src.tasks.ball_detection.data.selection import (
        DatasetSpec,
        Selection,
        TrainingInputs,
    )
    from src.tasks.ball_detection.evaluation.holdout_inference import FramePredictions
    from src.tasks.ball_detection.evaluation.holdout_metrics import (
        clip_references,
        summarize_holdout,
    )

    root = meiji_3cam_root
    clip = BallDataset(root, "meiji").clips[0]
    path = root / clip.annotation
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    rows[3]["point"] = dict(rows[0]["point"], kind="occlusion_estimated",
                            reported_visibility="occluded", occluded=True)
    rows[3]["normalized_xy"] = rows[0]["normalized_xy"]
    _rewrite_jsonl(root, path, rows)
    spec = DatasetSpec(name="meiji", root=root.name)
    inputs = TrainingInputs(Selection(datasets=[spec], teacher="observed_only", source_weights=None),
                            root.parent.joinpath)
    refs = clip_references(inputs, clip.clip_id)
    predictions = FramePredictions(
        refs.uv.copy(), np.asarray([1, 0, 1, 0], np.float32),
        refs.uv[:, None], np.ones((4, 1), np.float32), np.ones((4, 1), bool),
        np.zeros(4, np.int64), np.arange(4, dtype=np.int64),
    )
    result = summarize_holdout(refs, predictions, score_threshold=0.5, distance_px=20, near_wrist_px=100)
    assert result["overall_observed"]["reference_frames"] == 2
    assert result["overall_observed"]["recall"] == 1
    assert result["visibility/not_occluded"]["reference_frames"] == 3
    assert result["visibility/unlocated_or_unreviewed"]["frames"] == 0
    for name in ("point_kind/interpolated", "point_kind/occlusion_estimated", "visibility/occluded"):
        assert result[name]["reference_frames"] == 1
        assert result[name]["recall"] == 0


def test_integer_choices_take_json_integers_only() -> None:
    """``Literal`` alone takes ``true`` as 1 and ``2.0`` as 2, even in strict mode: a
    stored choice (visibility, flag, class, side) must be the integer the source wrote."""
    choices: dict[str, Any] = {
        "TrackNet visibility": TrackNetFrame.model_fields["visibility"].annotation,
        "TrackNet status": TrackNetFrame.model_fields["raw_status"].annotation,
        "TTHQ ball flag": TthqFrame.model_fields["ball_flag"].annotation,
        "event side": Sides,
        "serve number": ServeAttempt.model_fields["serve_number"].annotation,
    }
    for name, choice in choices.items():
        adapter: TypeAdapter[Any] = TypeAdapter(choice)
        for written in ("true", "false", "1.0", "2.0"):
            with pytest.raises(ValueError, match="expected an integer"):
                adapter.validate_json(written)
        assert adapter.validate_json("1") == 1, name
    # A reported visibility is either a flag or a code: true stays a flag, 2.0 is neither.
    reported: TypeAdapter[Any] = TypeAdapter(ReportedVisibility)
    assert reported.validate_json("true") is True
    assert reported.validate_json("2") == 2
    with pytest.raises(ValueError, match="expected an integer"):
        reported.validate_json("2.0")
    row = {"frame_index": 0, "pts": 0, "is_target": False}
    with pytest.raises(ValueError, match="expected an integer, got True"):
        LatteMvFrame.model_validate_json(json.dumps({**row, "visibility": True, "raw_x": 0, "raw_y": 0}))
    box = {"cx": 0.5, "cy": 0.5, "w": 0.1, "h": 0.1}
    with pytest.raises(ValueError, match="expected an integer, got False"):
        YoloBox.model_validate_json(json.dumps({**box, "class_id": False}))
    with pytest.raises(ValueError, match="expected an integer, got 0.0"):
        YoloBox.model_validate_json(json.dumps({**box, "class_id": 0.0}))
    assert YoloBox.model_validate_json(json.dumps({**box, "class_id": 0})).class_id == 0


def test_stored_fractions_take_json_fractions_only() -> None:
    """The writer stores external coordinates and boxes as fractions (``764.0``): a plain
    ``float`` field would take ``764``, or an integer it cannot hold, without a sign."""
    row = {"frame_index": 0, "pts": 0, "is_target": False}
    tta = {**row, "visibility": "V0"}
    tthq = {**row, "ball_flag": 2, "source_events": [], "event": "none"}
    for model, document in ((TtaFrame, tta), (TthqFrame, tthq)):
        assert model.model_validate_json(json.dumps({**document, "raw_x": 764.0, "raw_y": 585.0})).raw_x == 764.0
        for written in (764, 2**53 + 1):
            with pytest.raises(ValueError, match=f"expected a JSON fraction such as 764.0, got {written}"):
                model.model_validate_json(json.dumps({**document, "raw_x": written, "raw_y": 585.0}))
    box = {"class_id": 0, "cx": 0.5, "cy": 0.5, "h": 0.1}
    assert YoloBox.model_validate_json(json.dumps({**box, "w": 1.0})).w == 1.0
    with pytest.raises(ValueError, match="expected a JSON fraction such as 764.0, got 1"):
        YoloBox.model_validate_json(json.dumps({**box, "w": 1}))
