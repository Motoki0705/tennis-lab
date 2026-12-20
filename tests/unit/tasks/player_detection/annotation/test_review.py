from __future__ import annotations

import pytest
from pydantic import ValidationError

from src.tasks.player_detection.annotation.review.contracts import (
    PlayerReviewPolicy,
)


def test_policy_requires_all_explicit_values_and_definitions() -> None:
    policy = PlayerReviewPolicy(
        target_definition="court players",
        bbox_definition="visible pixels",
        allow_prediction_confirmation=True,
        minimum_reviewed_target_fraction=0.0,
        minimum_resolved_target_fraction=0.0,
        minimum_image_scale=0.5,
        minimum_full_frame_image_scale=0.5,
        unreviewed_teacher="exclude",
        supervision="observed_only",
    )
    for key in (
        "target_definition",
        "bbox_definition",
        "allow_prediction_confirmation",
        "minimum_reviewed_target_fraction",
        "minimum_resolved_target_fraction",
        "minimum_image_scale",
        "minimum_full_frame_image_scale",
        "supervision",
    ):
        data = policy.model_dump(mode="json")
        del data[key]
        with pytest.raises(ValidationError):
            PlayerReviewPolicy.model_validate(data)
    with pytest.raises(ValidationError, match="explicit"):
        PlayerReviewPolicy.model_validate(
            {**policy.model_dump(), "bbox_definition": " "}
        )
