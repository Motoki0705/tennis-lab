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


def test_pinned_revision_changes_refuse_stale_scene_and_sample(versions):
    service = ScaleReviewService(versions)
    selected = service.scenes()[0]
    entry = service.entries[selected["id"]]
    path = entry["root"] / entry["scene"]["asset_manifest_path"]
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(RuntimeError, match="changed"):
        service.load(selected["id"], selected["revision"])
    with pytest.raises(ValueError, match="hash mismatch"):
        ScaleReviewService(versions)
