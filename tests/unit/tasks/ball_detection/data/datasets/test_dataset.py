"""Source facts, inventory integrity and frame coverage at the public boundary."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.tasks.ball_detection.data.datasets.reader import BallDataset, decode_bgr
from src.tasks.ball_detection.data.datasets.writer import dataset_writer
from tests.support.tasks.ball_detection.data.datasets.dataset_fixtures import (
    _SIZE,
    _pixels,
    _rewrite_jsonl,
    _seal_fixture_change,
)
from tests.support.tasks.ball_detection.data.datasets.dataset_fixtures import (
    meiji_3cam_root as meiji_3cam_root,
)
from tests.support.tasks.ball_detection.data.datasets.dataset_fixtures import (
    meiji_4cam_root as meiji_4cam_root,
)
from tests.support.tasks.ball_detection.data.datasets.dataset_fixtures import (
    tracknet_root as tracknet_root,
)
from tests.support.tasks.ball_detection.data.datasets.dataset_fixtures import (
    web_root as web_root,
)
from tests.support.tasks.ball_detection.revision import fixed_revision as fixed_revision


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


def test_jpeg_accepts_progressive_scans_and_embedded_thumbnail() -> None:
    ok, image = cv2.imencode(".jpg", _pixels(31), [cv2.IMWRITE_JPEG_PROGRESSIVE, 1])
    assert ok
    jpg = image.tobytes()
    app = b"\xff\xe1" + (len(jpg) + 2).to_bytes(2, "big") + jpg
    assert np.array_equal(decode_bgr(jpg[:2] + app + jpg[2:], _SIZE), _pixels(31))
