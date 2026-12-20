"""Prediction provenance and corruption controls without any model or dataset."""

import json
from pathlib import Path

import pytest

from src.tasks.ball_refiner_3d.visualization.dataset_review.artifacts import (
    read_receipt,
)
from src.tasks.ball_refiner_3d.visualization.dataset_review.contracts import (
    SCHEMA,
    Augmentation,
    ReviewRequest,
)


def test_missing_switch_keeps_noise_settings_and_original_profile() -> None:
    request = ReviewRequest(
        rally="rally",
        manifest_sha256="a" * 64,
        augmentation=Augmentation(
            event_probability=0.5,
            isolated_probability=0.2,
            gap_min=2,
            gap_max=6,
            noise_p95_px=5.0,
            jitter_sigma_px=1.0,
            outlier_probability=0.05,
            triangulation_steps=1,
        ),
        augmentation_seed=1,
        flow_seed=2,
        missing_enabled=False,
    )
    corruption = request.corruption()
    assert corruption.event_probability == corruption.isolated_probability == 0
    assert corruption.noise_p95_px == 5.0 and corruption.jitter_sigma_px == 1.0
    assert request.profile()["augmentation"]["event_probability"] == 0.5
    assert request.profile()["missing_enabled"] is False


@pytest.mark.parametrize("field", ["checkpoint_sha256", "manifest_sha256", "evaluation_profile"])
def test_mismatched_receipt_rejected_before_prediction_read(tmp_path: Path, field: str) -> None:
    receipt = {
        "schema": SCHEMA,
        "checkpoint_sha256": "a" * 64,
        "manifest_sha256": "b" * 64,
        "evaluation_profile": {"flow_seed": 1},
    }
    receipt[field] = {"flow_seed": 2} if field == "evaluation_profile" else "c" * 64
    (tmp_path / "receipt.json").write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="対応が一致しません"):
        read_receipt(tmp_path, "a" * 64, "b" * 64, {"flow_seed": 1})
