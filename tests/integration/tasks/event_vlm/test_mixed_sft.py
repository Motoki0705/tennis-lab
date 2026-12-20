from __future__ import annotations

from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.tasks.event_vlm.db_qa import sha256_file_stream
from src.tasks.event_vlm.db_qa.bundle import (
    load_bundled_video_payloads,
    pack_db_qa_media_bundle,
    repack_pinned_v1_train_bundle,
    validate_bundle_records,
)
from src.utils.io import write_json_atomic
from tests.support.tasks.event_sft import (
    _make_db_qa_record,
    _write_color_mp4,
)


def test_repack_pinned_v1_train_bundle_preserves_jpeg_bytes(tmp_path: Path) -> None:
    record = _make_db_qa_record(cameras=1)
    bundle = tmp_path / "v1"
    bundle.mkdir()
    frames = []
    for color in ((210, 12, 55), (45, 85, 120), (31, 220, 7)):
        buffer = BytesIO()
        Image.new("RGB", (16, 16), color).save(buffer, format="JPEG")
        frames.append(buffer.getvalue())
    payload = bundle / "video.npz"
    np.savez(
        payload,
        fps=np.array(10.0),
        frame_indices=np.array([0, 3, 6]),
        num_videos=np.array(1),
        video_0=np.array(frames, dtype=object),
    )
    manifest = bundle / "manifest.json"
    write_json_atomic(
        manifest,
        {
            "schema_version": "event_vlm.db_qa_media_bundle.v1",
            "allowed_splits": ["train"],
            "unique_variants": 1,
            "jpeg_quality": 92,
            "entries": {
                record.variant_id: {
                    "path": payload.name,
                    "sha256": sha256_file_stream(payload),
                    "bytes": payload.stat().st_size,
                    "layout": "separate",
                    "num_videos": 1,
                    "num_frames": 3,
                    "composed_size": [16, 16],
                    "split": "train",
                },
            },
        },
    )
    destination = tmp_path / "v2"
    manifest_pin = sha256_file_stream(manifest)
    with pytest.raises(ValueError, match="requires train records"):
        repack_pinned_v1_train_bundle(
            [_make_db_qa_record(split="val", cameras=1)],
            bundle,
            manifest_pin,
            destination,
        )
    result = repack_pinned_v1_train_bundle(
        [record, record], bundle, manifest_pin, destination
    )
    validate_bundle_records([record], result)
    assert result["unique_variants"] == 1
    entry = result["entries"][record.variant_id]
    with np.load(destination / entry["path"], allow_pickle=False) as arrays:
        assert arrays["video_0"].tobytes() == b"".join(frames)
        np.testing.assert_array_equal(
            arrays["video_0_offsets"],
            [0, len(frames[0]), len(frames[0] + frames[1]), sum(map(len, frames))],
        )
    (video,) = load_bundled_video_payloads(record, destination, result)
    assert video.indices == (0, 3, 6)


def test_pack_and_load_db_qa_media_bundle_sync_and_tamper_check(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    red = (210, 30, 30)
    blue = (30, 30, 210)
    green = (30, 210, 30)
    _write_color_mp4(raw_dir / "cam0.mp4", [red] * 12)
    _write_color_mp4(raw_dir / "cam1.mp4", [blue] * 10 + [red] * 12)
    _write_color_mp4(raw_dir / "cam2.mp4", [green] * 20 + [red] * 12)
    _write_color_mp4(raw_dir / "cam3.mp4", [blue] * 30 + [red] * 12)
    media_sha = {
        f"cam{i}": sha256_file_stream(raw_dir / f"cam{i}.mp4") for i in range(4)
    }

    recs = [_make_db_qa_record(split="train", media_sha256=media_sha)]
    assert recs

    bundle_dir = tmp_path / "bundle"
    manifest = pack_db_qa_media_bundle(
        recs, raw_dir, bundle_dir, allowed_splits=("train",)
    )
    assert manifest["unique_variants"] == len({r.variant_id for r in recs})

    for rec in recs:
        payloads = load_bundled_video_payloads(rec, bundle_dir, manifest)
        expected_w, expected_h = rec.window.composed_size
        assert payloads[0].frames.shape[1:] == (expected_h, expected_w, 3)
        # All synced cameras decode RED (R > 150, B < 80) despite different offsets!
        assert float(payloads[0].frames[:, :, :, 0].mean()) > 150.0
        assert float(payloads[0].frames[:, :, :, 2].mean()) < 80.0

    # Tampered file must fail SHA-256 verification.
    first_entry = next(iter(manifest["entries"].values()))
    archive_path = bundle_dir / first_entry["path"]
    with np.load(archive_path, allow_pickle=False) as archive:
        assert archive["video_0"].dtype == np.uint8
        offsets = archive["video_0_offsets"]
        assert offsets.dtype == np.int64 and len(offsets) == 4
        assert offsets[0] == 0 and offsets[-1] == len(archive["video_0"])
    archive_path.write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_bundled_video_payloads(recs[0], bundle_dir, manifest)

    # Test split is strictly rejected.
    with pytest.raises(ValueError, match="test split is strictly forbidden"):
        pack_db_qa_media_bundle(
            recs, raw_dir, tmp_path / "bad_bundle", allowed_splits=("test",)
        )
