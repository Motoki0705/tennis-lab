from __future__ import annotations

from dataclasses import fields
from pathlib import Path

import numpy as np
import pytest

from src.synthetic_data_generation.dataset.court.shards import (
    CourtRenderedSample,
    validate_rendered_sample,
)
from tests.support.synthetic_data_generation.dataset.court.shards_fixtures import (
    _rendered,
    _sample,
)


def test_renderer_array_shape_and_dtype_fail_closed(tmp_path: Path) -> None:
    sample = _sample()
    rendered = _rendered(tmp_path / "shard-000", sample)
    np.save(rendered.depth_path, np.ones((3, 4, 1), dtype=np.float64))
    with pytest.raises(TypeError, match="float32"):
        validate_rendered_sample(rendered)


def test_rendered_sample_inventory_cannot_retain_dense_nht_arrays() -> None:
    field_names = {field.name for field in fields(CourtRenderedSample)}

    assert "validated_arrays" not in field_names
    assert {
        "rgb_path",
        "rgb_preview_path",
        "alpha_path",
        "alpha_preview_path",
        "depth_path",
    } <= field_names
