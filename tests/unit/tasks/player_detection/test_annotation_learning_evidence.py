from __future__ import annotations

import pytest

from src.tasks.player_detection.training.annotation.contracts import (
    PlayerSelectionPolicy,
)
from src.tasks.player_detection.training.annotation.evaluation import (
    rejection_reasons,
)


def test_negative_support_and_fp_are_independent_selection_requirements() -> None:
    policy = PlayerSelectionPolicy(
        minimum_validation_frames=2,
        minimum_target_instances=1,
        minimum_map=0.5,
        minimum_map_improvement=0.1,
        maximum_precision_regression=0.2,
        maximum_recall_regression=0.2,
        maximum_negative_fp_per_image=0.5,
        minimum_negative_frames=2,
    )
    before = {"map": 0.5, "precision": 1.0, "recall": 1.0}
    after = {"map": 0.75, "precision": 0.9, "recall": 0.9}
    support = {
        "images": 3.0,
        "target_instances": 1.0,
        "negative_images": 2.0,
        "negative_false_positives": 1.0,
    }
    assert rejection_reasons(before, after, support, policy) == ()
    assert "confirmed-absence FP rate exceeds" in " ".join(
        rejection_reasons(
            before, after, {**support, "negative_false_positives": 2.0}, policy
        )
    )
    assert "unmeasured" in " ".join(
        rejection_reasons(before, after, {**support, "negative_images": 0.0}, policy)
    )
    with pytest.raises(ValueError, match="positive minimum support"):
        PlayerSelectionPolicy.model_validate(
            {**policy.model_dump(), "minimum_negative_frames": 0}
        )
