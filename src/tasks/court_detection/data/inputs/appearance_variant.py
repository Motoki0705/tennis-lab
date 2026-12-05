"""JPEG replacements bound to an explicit ordered training subset."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import cv2
import numpy as np
from PIL import Image

from src.synthetic_data_generation.dataset.court.scale.publication import contained
from src.tasks.court_detection.data.contracts import CourtSampleRecord

APPEARANCE_VARIANT_SCHEMA = "court_dataset_appearance_variant_v1"


@dataclass(frozen=True, slots=True)
class AppearanceImage:
    path: Path
    sha256: str

    def load(self, record: CourtSampleRecord) -> Image.Image:
        jpeg = self.path.read_bytes()
        if hashlib.sha256(jpeg).hexdigest() != self.sha256:
            raise ValueError(f"Appearance JPEG checksum mismatch: {record.sample_id}")
        if not jpeg.startswith(b"\xff\xd8") or not jpeg.endswith(b"\xff\xd9"):
            raise ValueError(f"Invalid appearance JPEG: {record.sample_id}")
        image = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
        width = cast(int, record.payload["width"])
        height = cast(int, record.payload["height"])
        if image is None or image.shape != (height, width, 3):
            raise ValueError(f"Appearance JPEG size mismatch: {record.sample_id}")
        return Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))


def read_appearance_variant(
    path: Path,
    *,
    train_subset_sha256: str,
    train_records: Sequence[CourtSampleRecord],
) -> tuple[str, dict[str, AppearanceImage]]:
    payload = path.read_bytes()
    document = json.loads(payload)
    if (
        not isinstance(document, dict)
        or set(document) != {"schema", "train_subset_sha256", "replacements"}
        or document["schema"] != APPEARANCE_VARIANT_SCHEMA
        or document["train_subset_sha256"] != train_subset_sha256
    ):
        raise ValueError("Appearance variant schema or training subset hash mismatch.")
    rows = document["replacements"]
    if not isinstance(rows, list) or not rows:
        raise ValueError("Appearance variant requires an explicit replacement list.")
    root = path.resolve(strict=True).parent
    records = {record.sample_id: record for record in train_records}
    replacements: dict[str, AppearanceImage] = {}
    for row in rows:
        if (
            not isinstance(row, dict)
            or set(row) != {"sample_id", "path", "sha256"}
            or any(not isinstance(value, str) for value in row.values())
        ):
            raise ValueError("Appearance variant replacement fields are invalid.")
        key = row["sample_id"]
        if key not in records or key in replacements:
            raise ValueError(f"Duplicate or non-training appearance ID: {key}")
        replacement = AppearanceImage(contained(root, row["path"]), row["sha256"])
        replacement.load(records[key])
        replacements[key] = replacement
    return hashlib.sha256(payload).hexdigest(), replacements
