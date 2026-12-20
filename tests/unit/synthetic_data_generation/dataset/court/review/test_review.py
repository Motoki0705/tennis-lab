"""Review must bind images to labels and never serve files outside an owner."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from src.synthetic_data_generation.dataset.court.review.service import (
    ReviewService,
    contained_file,
)
from src.synthetic_data_generation.dataset.court.schema import CourtDatasetSchemaVersion
from src.synthetic_data_generation.visualization.overlays import render_court_overlay
from src.synthetic_data_generation.visualization.sources import CourtSourceFrame
from tests.support.court_review import owner as owner


def test_file_and_scene_symlinks_cannot_escape(tmp_path: Path) -> None:
    root = tmp_path / "scenes"
    root.mkdir()
    outside = tmp_path / "secret.json"
    outside.write_text("{}")
    (root / "link").symlink_to(outside)
    with pytest.raises(ValueError, match="escapes"):
        contained_file(root, "link")
    (root / "external").symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError, match="escapes"):
        ReviewService(root).scene_root("external")


@pytest.mark.parametrize("version", list(CourtDatasetSchemaVersion))
def test_image_only_overlay_has_no_metadata_panels(
    version: CourtDatasetSchemaVersion,
) -> None:
    rgb: NDArray[np.float32] = np.full((240, 420, 3), 0.5, dtype=np.float32)
    frame = CourtSourceFrame(
        rgb=rgb,
        sample_id="sample",
        view_id="view",
        trajectory_frame_index=0,
        projection={"courts": []},
        schema_version=version,
    )
    plain = render_court_overlay(frame, trajectory_id="path", show_metadata=False)
    assert np.all(plain == 128)
    decorated = render_court_overlay(frame, trajectory_id="path")
    assert not np.array_equal(plain, decorated)
