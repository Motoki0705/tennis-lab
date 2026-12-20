from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest

from src.tasks.event_vlm.db_qa.bundle import (
    decode_bundle_entry,
    load_pinned_val_bundle_entries,
    pack_db_qa_media_bundle,
)
from src.utils.io import write_json_atomic
from tests.support.tasks.event_generation import inputs as inputs
from tests.support.tasks.event_sft import (
    _make_db_qa_record,
    _write_color_mp4,
)


def test_pinned_val_v1_bundle_uses_the_shared_payload_decoder(tmp_path: Path) -> None:
    record = _make_db_qa_record(split="val", cameras=1)
    raw = tmp_path / "raw"
    _write_color_mp4(raw / "cam0.mp4", [(50, 100, 150)] * 12)
    bundle = tmp_path / "bundle"
    packed = pack_db_qa_media_bundle([record], raw, bundle, allowed_splits=("val",))
    entry = packed["entries"][record.variant_id]
    (expected_video,) = decode_bundle_entry(record, bundle, entry)
    payload = bundle / entry["path"]
    with np.load(payload, allow_pickle=False) as packed_arrays:
        arrays = {
            name: packed_arrays[name] for name in ("fps", "frame_indices", "num_videos")
        }
        jpegs = packed_arrays["video_0"]
        offsets = packed_arrays["video_0_offsets"]
        # Reproduce the v1 writer's object array of individual JPEG byte strings.
        arrays["video_0"] = np.array(
            [
                jpegs[a:b].tobytes()
                for a, b in zip(offsets[:-1], offsets[1:], strict=True)
            ],
            dtype=object,
        )
    np.savez(payload, **arrays)
    raw_payload = payload.read_bytes()
    entry["sha256"] = hashlib.sha256(raw_payload).hexdigest()
    entry["bytes"] = len(raw_payload)
    del entry["record_sha256"], entry["frame_contract_sha256"]
    v1_manifest = {
        **{
            key: packed[key] for key in ("entries", "unique_variants", "allowed_splits")
        },
        "schema_version": "event_vlm.db_qa_media_bundle.v1",
    }
    path = bundle / "manifest.json"
    write_json_atomic(path, v1_manifest)
    pin = hashlib.sha256(path.read_bytes()).hexdigest()
    entries = load_pinned_val_bundle_entries(bundle, pin, [record])
    (video,) = decode_bundle_entry(
        record, bundle, entries[record.variant_id], legacy_v1=True
    )
    assert video.fps == 10 and video.indices == (0, 3, 6)
    assert video.frames.shape == (3, 16, 16, 3)
    np.testing.assert_array_equal(video.frames, expected_video.frames)

    entries[record.variant_id]["num_frames"] = 4
    write_json_atomic(path, {**v1_manifest, "entries": entries})
    with pytest.raises(ValueError, match="SHA-256"):
        load_pinned_val_bundle_entries(bundle, pin, [record])
    with pytest.raises(ValueError, match="bundle video metadata differs"):
        load_pinned_val_bundle_entries(
            bundle, hashlib.sha256(path.read_bytes()).hexdigest(), [record]
        )
