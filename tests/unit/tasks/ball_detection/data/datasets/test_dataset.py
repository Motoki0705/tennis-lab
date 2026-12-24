"""Source facts, inventory integrity and frame coverage at the public boundary."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from pydantic import TypeAdapter

from src.tasks.ball_detection.data.datasets.contracts import (
    LatteMvFrame,
    ReportedVisibility,
    TrackNetFrame,
    TtaFrame,
    TthqFrame,
    YoloBox,
)
from src.tasks.ball_detection.data.datasets.events import ServeAttempt, Sides
from src.tasks.ball_detection.data.datasets.reader import BallDataset, decode_bgr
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
from tests.support.tasks.ball_detection.training_data import meiji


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


def test_jpeg_accepts_progressive_scans_and_embedded_thumbnail() -> None:
    ok, image = cv2.imencode(".jpg", _pixels(31), [cv2.IMWRITE_JPEG_PROGRESSIVE, 1])
    assert ok
    jpg = image.tobytes()
    app = b"\xff\xe1" + (len(jpg) + 2).to_bytes(2, "big") + jpg
    assert np.array_equal(decode_bgr(jpg[:2] + app + jpg[2:], _SIZE), _pixels(31))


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


def test_a_limited_dataset_leaves_the_other_clips_unread(tmp_path: Path) -> None:
    meiji(tmp_path, ["train", "test"], 4)
    root = tmp_path / "ball_detection/meiji"
    train, test = (f"meiji/{recording}/clip_000/cam0" for recording in ("video_002", "video_001"))
    assert len(BallDataset(root, "meiji").read_clip(test)) == 4
    for path in (root / "recordings/video_001").rglob("*.json*"):
        path.write_bytes(b"?" * path.stat().st_size)
    with pytest.raises(ValueError, match="video_001"):
        BallDataset(root, "meiji")
    dataset = BallDataset(root, "meiji", clip_ids=[train])
    assert len(dataset.read_clip(train)) == 4 and dataset.split_of(test) == "test"
    with pytest.raises(ValueError, match="not one of the clips"):
        dataset.read_clip(test)
