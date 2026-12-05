"""Verify each variant and its no-edit calibration before launching a fit."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from src.synthetic_data_generation.dataset.court.scale.core import digest
from src.synthetic_data_generation.dataset.court.scale.publication import read_json
from src.tasks.court_detection.data.contracts import CourtSampleRecord
from src.tasks.court_detection.data.inputs.appearance_variant import (
    read_appearance_variant,
)

QA_NAME = "no-edit-qa.json"
QA_SHA_FIELD = "no_edit_geometry_qa_sha256"
QA_SCHEMA = "court_weather_sun_qa_metrics_v2"
ANCHORS_SHA = "b16ac69a66db63d2f4bcddfa5e180edfb5d6585263e3a56468bb8644a66e8984"
QA_CHECKS = {"complete_finite_inventory", "displacement_p95", "vendor_missing"}
TRAIN_COUNT = 2048
EDIT_COUNT = 1024


def check_geometry_qa(
    report: dict[str, Any], calibration: list[dict[str, Any]], view_sha: str
) -> None:
    if (
        report.get("schema") != QA_SCHEMA
        or report.get("view_manifest_sha256") != view_sha
        or report.get("anchors_sha256") != ANCHORS_SHA
        or report.get("geometry_rule", {}).get("name") != "a0_court_stripes_v2"
    ):
        raise ValueError(
            "QA does not identify the common B00 geometry rule and anchors."
        )
    views = report["views"]
    expected = [
        (row["base_sample_id"], row["a0_jpeg"]["sha256"]) for row in calibration
    ]
    actual = [(row["base_sample_id"], row["a0_jpeg_sha256"]) for row in views]
    if len(expected) != 32 or len(set(expected)) != 32 or actual != expected:
        raise ValueError("QA does not cover the ordered 32 frozen calibration views.")

    checks = report["checks"]
    geometry = report["geometry"]
    p95 = geometry["p95_px512"]
    missing = geometry["vendor_missing"]
    thresholds = report["thresholds"]
    if (
        report.get("passed") is not True
        or set(checks) != QA_CHECKS
        or any(check is not True for check in checks.values())
        or report["unexpected_files"] != []
        or report["invalid_images"] != []
        or any(
            row["image_error"] is not None or not row["vendor_sha256"] for row in views
        )
        or geometry["a0_anchors"] != 88
        or type(p95) not in (int, float)
        or not 0 <= p95 <= thresholds["max_p95_px512"] <= 2.0
        or type(missing) is not int
        or not 0 <= missing <= thresholds["max_vendor_missing"] <= 4
        or geometry["paired"] + missing != 88
    ):
        raise ValueError("The common 32-view no-edit geometry QA did not pass.")


def load_publication(inputs: Path, condition: str) -> tuple[Path, dict[str, Any]]:
    root = inputs / "pool" / "appearance" / condition
    return root, read_json(root / "publication.json")


def check_ready(
    inputs: Path,
    condition: str,
    views: dict[str, Any],
    foundation: dict[str, Any],
    variant_sha: str | None,
    qa_sha: str | None,
) -> None:
    root, publication = load_publication(inputs, condition)
    if (
        not variant_sha
        or not qa_sha
        or publication.get("variant_sha256") != variant_sha
        or publication.get(QA_SHA_FIELD) != qa_sha
    ):
        raise ValueError("Publication must pin both variant and no-edit QA SHA-256.")
    view_sha = foundation["view_manifest_sha256"]
    if (
        publication.get("condition") != condition
        or publication.get("view_manifest_sha256") != view_sha
    ):
        raise ValueError("Publication condition or frozen view manifest changed.")
    qa_payload = (root / QA_NAME).read_bytes()
    if hashlib.sha256(qa_payload).hexdigest() != qa_sha:
        raise ValueError("No-edit QA receipt SHA-256 mismatch.")
    check_geometry_qa(json.loads(qa_payload), views["calibration"], view_sha)

    rows = views["train"]
    records = [
        CourtSampleRecord(
            row["sample_id"],
            "train",
            root / "variant.json",
            root / "publication.json",
            {"width": row["camera"]["width"], "height": row["camera"]["height"]},
        )
        for row in rows
    ]
    actual_sha, replacements = read_appearance_variant(
        root / "variant.json",
        train_subset_sha256=foundation["selection_files"]["train"]["sha256"],
        train_records=records,
    )
    if actual_sha != variant_sha:
        raise ValueError("Appearance variant SHA-256 mismatch.")
    edited = [row for row in rows if row["edit"] is not None]
    if (
        len(rows) != TRAIN_COUNT
        or len(edited) != EDIT_COUNT
        or list(replacements) != [row["sample_id"] for row in edited]
    ):
        raise ValueError(
            "Replacement IDs must equal the ordered freeze of 1,024 edits."
        )
    if any(
        replacements[row["sample_id"]].sha256 == row["a0_jpeg"]["sha256"]
        for row in edited
    ):
        raise ValueError("An edited JPEG equals its A0 bytes.")

    expected = {
        "images": TRAIN_COUNT,
        "edits": EDIT_COUNT,
        "unchanged_images": TRAIN_COUNT - EDIT_COUNT,
        "ordered_ids_sha256": digest([row["sample_id"] for row in rows]),
        "ordered_sparse_rows_sha256": digest(
            [row["sparse_row_sha256"] for row in rows]
        ),
        "ordered_jpeg_sha256": digest(
            [
                replacements[row["sample_id"]].sha256
                if row["sample_id"] in replacements
                else row["a0_jpeg"]["sha256"]
                for row in rows
            ]
        ),
    }
    if any(publication.get(key) != value for key, value in expected.items()):
        raise ValueError("Publication inventory or training order digest changed.")
