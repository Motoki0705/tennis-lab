from __future__ import annotations

import json
from typing import Any

import numpy as np
import pytest

from src.synthetic_data_generation.dataset.court.review.service import (
    ReviewService,
)
from tests.support.court_review import owner as owner


def test_labels_must_match_selected_sample(
    owner: tuple[ReviewService, dict[str, Any], str],
) -> None:
    service, sample, revision = owner
    label = dict(sample, sample_id="different")
    (service.root / "B00/datasets/court/label.json").write_text(json.dumps(label))
    with pytest.raises(ValueError, match="binding mismatch"):
        service.overlay("B00", revision, "sample-1", 40)


def test_nan_rgb_is_an_explicit_error(
    owner: tuple[ReviewService, dict[str, Any], str],
) -> None:
    service, _, revision = owner
    np.save(
        service.root / "B00/datasets/court/rgb.npy",
        np.full((40, 80, 3), np.nan, dtype=np.float32),
    )
    with pytest.raises(ValueError, match="RGB must be finite"):
        service.overlay("B00", revision, "sample-1", 40)
