"""Check the W1-compatible court measurements and complete-view accounting."""

import json
from pathlib import Path

import numpy as np
import pytest
import weather_strength as strength
from frozen_views import FrozenViews
from shards import RECEIPT_SCHEMA
from smoke import _measure_attenuation


def test_court_strength_keeps_pixel_centers_and_excludes_the_rest_of_the_view(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pose = np.diag([1.0, -1, -1, 1])
    pose[2, 3] = 4
    view = {
        "width": 3,
        "height": 1,
        "K": np.eye(3),
        "camera_to_nht_scene": pose,
        "near": 0.01,
        "far": 50,
    }
    geometry = {
        "nht_scene_units_per_metre": 1.0,
        "court_transforms": {"court-000": np.eye(4)},
    }
    monkeypatch.setattr(
        strength, "roi_mask", lambda _record, _near: np.array([[True, False, True]])
    )
    result = strength.court_strength(np.array([[0.25, 0, 0.8]]), view, {}, geometry)
    nearby, middle, far, beyond = result["distance_bins"]
    assert nearby["pixels"] == middle["pixels"] == 1
    assert nearby["attenuation_p50"] == pytest.approx(0.75)
    assert middle["attenuation_p50"] == pytest.approx(0.2)
    assert (
        far["pixels"] == beyond["pixels"] == result["court_without_proxy_pixels"] == 0
    )


def test_strength_summary_weights_views_and_rejects_duplicate_ids() -> None:
    assignment = {"kind": "rain", "strength": "weak"}
    first = _measure_attenuation(
        np.array([[0.8]]), np.array([[1.0]]), np.array([[True]])
    )
    second = _measure_attenuation(
        np.array([[0.2, 0.2, 0.2]]), np.ones((1, 3)), np.ones((1, 3), dtype=bool)
    )
    expected = {"court-A": assignment, "court-B": assignment}
    rows = [
        {"base_sample_id": "court-A", "weather": assignment, "attenuation": first},
        {"base_sample_id": "court-B", "weather": assignment, "attenuation": second},
    ]
    report = strength.summarize_strength(expected, rows)
    group = report["rain-weak"]
    assert group["views"] == 2
    assert group["distance_bins"][0]["pixels"] == 4
    assert group["distance_bins"][0]["view_p10_p50_p90"][
        "attenuation_p50"
    ] == pytest.approx([0.26, 0.5, 0.74])
    assert group["distance_bins"][1]["view_p10_p50_p90"]["attenuation_p50"] is None
    with pytest.raises(ValueError, match="exactly once"):
        strength.summarize_strength(expected, [rows[0], rows[0]])


def test_collect_reads_the_common_published_shard_layout(tmp_path: Path) -> None:
    attenuation = _measure_attenuation(
        np.array([[0.75]]), np.array([[4.0]]), np.array([[True]])
    )
    samples = []
    for shard_index in range(8):
        cohort = []
        weather = {
            "kind": ("rain", "fog")[shard_index // 4],
            "strength": ("weak", "medium")[(shard_index // 2) % 2],
        }
        for i in range(shard_index * 128, (shard_index + 1) * 128):
            key = f"{i:064x}"
            samples.append(
                {
                    "base_sample_id": key,
                    "sample_id": f"B00:{key}",
                    "camera": {"camera_id": key, "width": 959, "height": 539},
                    "a0_jpeg": {"sha256": "1" * 64},
                    "edit": {"weather": weather},
                }
            )
            cohort.append(
                {
                    "base_sample_id": key,
                    "weather": weather,
                    "attenuation": attenuation,
                    "jpeg_sha256": "2" * 64,
                }
            )
        shard = tmp_path / f"{shard_index:04d}"
        shard.mkdir()
        (shard / "receipt.json").write_text(
            json.dumps(
                {
                    "schema": RECEIPT_SCHEMA,
                    "condition": "W2",
                    "settings_sha256": "settings",
                    "checkpoint_sha256": "checkpoint",
                    "base_sample_ids": [row["base_sample_id"] for row in cohort],
                    "jpeg_sha256": {
                        row["base_sample_id"]: row["jpeg_sha256"] for row in cohort
                    },
                }
            )
        )
        (shard / "w2-strength.json").write_text(
            json.dumps(
                {
                    "schema": strength.STRENGTH_SCHEMA,
                    "view_manifest_sha256": "frozen",
                    "settings_sha256": "settings",
                    "checkpoint_sha256": "checkpoint",
                    "views": cohort,
                }
            )
        )
    frozen = FrozenViews(tmp_path / "inputs", "frozen", {"samples": {"train": samples}})
    report = strength.collect_strength(frozen, tmp_path)
    assert report["n_views"] == 1024
    assert report["groups"]["fog-medium"]["views"] == 256
    assert report["groups"]["rain-weak"]["distance_bins"][0]["view_p10_p50_p90"][
        "coverage_10"
    ] == [1.0, 1.0, 1.0]
