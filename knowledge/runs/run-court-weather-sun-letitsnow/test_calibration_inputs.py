"""Keep truncated and changed MPM output out of the calibration renderer."""

import json

import pytest
from calibration_inputs import verify_tracks
from shard_adapter import file_sha256


def test_calibration_rejects_modified_tick_with_unchanged_size(tmp_path):
    expected = {"complete": True, "effect": "fog", "seed": 42}
    first = tmp_path / "000000.npy"
    first.write_bytes(b"original")
    tick = {"active": 1, "bytes": 8, "sha256": file_sha256(first)}
    for index in range(1, 500):
        (tmp_path / f"{index:06d}.npy").write_bytes(b"original")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({**expected, "ticks": [tick] * 500}))
    digest = file_sha256(manifest)

    report = verify_tracks(tmp_path, digest, expected, 7)
    assert report["files_hashed"] == 500
    assert report["last_qa_tick"] == 7
    # Check a tick outside the QA prefix to cover reuse of the complete episode.
    (tmp_path / "000499.npy").write_bytes(b"modified")
    with pytest.raises(ValueError, match=r"Changed track file .*000499\.npy"):
        verify_tracks(tmp_path, digest, expected, 7)
