
import pytest

from src.synthetic_data_generation.dataset.court.review.scale_service import (
    ScaleReviewService,
)
from tests.support.court_scale_review import versions as versions
from tests.unit.synthetic_data_generation.dataset.court.conftest import (
    captured_cameras as captured_cameras,
)
from tests.unit.synthetic_data_generation.dataset.court.conftest import (
    multi_court_layout as multi_court_layout,
)


def test_duplicate_explicit_version_is_rejected(versions):
    with pytest.raises(ValueError, match="Duplicate"):
        ScaleReviewService([versions[0], versions[0]])
