"""Read the foundation view manifest and its pinned RGB/projection records."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from typing import Any, cast

import numpy as np
from PIL import Image

from src.synthetic_data_generation.dataset.court.sample_store import open_court_store
from src.synthetic_data_generation.dataset.court.scale.core import digest
from src.synthetic_data_generation.dataset.court.scale.publication import contained
from src.utils.data.image_record_store import ImageRecordStore

VIEW_SCHEMA = "court_weather_sun_view_manifest_v1"
IMAGE_SIZE = (959, 539)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def decode_jpeg(data: bytes, size: tuple[int, int]) -> np.ndarray:
    if not data.startswith(b"\xff\xd8") or not data.endswith(b"\xff\xd9"):
        raise ValueError("Invalid JPEG markers.")
    try:
        with Image.open(BytesIO(data)) as image:
            if image.format != "JPEG" or image.mode != "RGB":
                raise ValueError("Expected an RGB JPEG.")
            if image.size != size:
                raise ValueError(f"JPEG size {image.size} differs from {size}.")
            if image.getexif().get(274, 1) != 1:
                raise ValueError("JPEG orientation must match the native raster.")
            rgb: np.ndarray = np.asarray(image)
    except Image.DecompressionBombError as exc:
        raise ValueError("JPEG dimensions exceed Pillow's decoding limit.") from exc
    if not np.isfinite(rgb).all():
        raise ValueError("Nonfinite JPEG pixels.")
    return rgb


@dataclass(frozen=True)
class FrozenViews:
    root: Path
    sha: str
    document: dict[str, Any]
    _stores: dict[Path, ImageRecordStore] = field(default_factory=dict, init=False)

    @classmethod
    def read(cls, root: Path, expected_sha: str) -> FrozenViews:
        root = root.resolve(strict=True)
        payload = (root / "view-manifest.json").read_bytes()
        sha = sha256(payload)
        if sha != expected_sha:
            raise ValueError("View manifest hash changed.")
        document = json.loads(payload)
        if not isinstance(document, dict) or document.get("schema") != VIEW_SCHEMA:
            raise ValueError("Expected the frozen B00 view manifest.")
        return cls(root, sha, document)

    def rows(self, role: str) -> list[dict[str, Any]]:
        rows = cast(list[dict[str, Any]], self.document["samples"][role])
        ids: set[str] = set()
        for row in rows:
            key = row["base_sample_id"]
            if (
                not re.fullmatch(r"[0-9a-f]{64}", key)
                or key in ids
                or row["sample_id"] != f"B00:{key}"
                or row["camera"]["camera_id"] != key
            ):
                raise ValueError(f"Invalid or duplicate B00 view ID: {key!r}")
            if (row["camera"]["width"], row["camera"]["height"]) != IMAGE_SIZE:
                raise ValueError(f"Expected native B00 dimensions for {key}.")
            if not re.fullmatch(r"[0-9a-f]{64}", row["a0_jpeg"]["sha256"]):
                raise ValueError(f"Invalid A0 JPEG hash for {key}.")
            ids.add(key)
        return rows

    def calibration(self) -> list[dict[str, Any]]:
        rows = self.rows("calibration")
        if len(rows) != 32 or len({row["trajectory_id"] for row in rows}) != 1:
            raise ValueError("Expected 32 calibration views on one frozen trajectory.")
        return rows

    def a0(self, row: dict[str, Any]) -> tuple[bytes, dict[str, Any]]:
        train_path = self.document["selection_files"]["train"]["path"]
        pool = contained(self.root, train_path).parent
        pin = row["a0_jpeg"]
        path = contained(pool, pin["store"], directory=True)
        if path not in self._stores:
            self._stores[path] = open_court_store(path)
        store = self._stores[path]
        record = store.record(pin["row"])
        if (
            record["sample_id"] != row["base_sample_id"]
            or digest(record) != row["sparse_row_sha256"]
            or record["camera"] != row["camera"]
        ):
            raise ValueError(f"A0 sparse row changed for {row['base_sample_id']}.")
        jpeg = store.jpeg(pin["row"])
        if sha256(jpeg) != pin["sha256"]:
            raise ValueError(f"A0 JPEG changed for {row['base_sample_id']}.")
        return jpeg, record
