
import pytest

from src.synthetic_data_generation.dataset.court.review.scale_service import (
    ScaleReviewService,
)
from tests.support.court_scale_review import versions as versions


def test_duplicate_explicit_version_is_rejected(versions):
    with pytest.raises(ValueError, match="Duplicate"):
        ScaleReviewService([versions[0], versions[0]])
