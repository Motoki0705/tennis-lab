"""The image-only overlay validates membership and bytes before training."""

from __future__ import annotations

import json

import numpy as np
import pytest

from src.tasks.court_detection.data.contracts import CourtSampleRecord
from src.tasks.court_detection.data.inputs.appearance_variant import (
    read_appearance_variant,
)
from src.utils.data.image_record_store import encode_rgb_jpeg, file_sha256


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("wrong_subset", "subset hash"),
        ("unknown_id", "non-training"),
        ("duplicate_id", "Duplicate"),
        ("wrong_size", "size mismatch"),
        ("corrupt_jpeg", "Invalid appearance JPEG"),
        ("wrong_digest", "checksum mismatch"),
        ("escape", "escapes"),
    ],
)
def test_appearance_variant_rejects_invalid_inputs(tmp_path, mutation, message):
    variant = tmp_path / "variant.json"
    image = tmp_path / "image.jpg"
    if mutation == "corrupt_jpeg":
        image.write_bytes(b"not a JPEG")
    else:
        actual_width = 8 if mutation == "wrong_size" else 6
        image.write_bytes(
            encode_rgb_jpeg(np.zeros((4, actual_width, 3), dtype=np.uint8))
        )
    record = CourtSampleRecord(
        "B00:train", "train", image, variant, {"width": 6, "height": 4}
    )
    expected_sha = "1" * 64
    row = {
        "sample_id": "B00:val" if mutation == "unknown_id" else record.sample_id,
        "path": "../image.jpg" if mutation == "escape" else image.name,
        "sha256": "0" * 64 if mutation == "wrong_digest" else file_sha256(image),
    }
    variant.write_text(
        json.dumps(
            {
                "schema": "court_dataset_appearance_variant_v1",
                "train_subset_sha256": "2" * 64
                if mutation == "wrong_subset"
                else expected_sha,
                "replacements": [row, row] if mutation == "duplicate_id" else [row],
            }
        )
    )
    with pytest.raises(ValueError, match=message):
        read_appearance_variant(
            variant, train_subset_sha256=expected_sha, train_records=(record,)
        )
