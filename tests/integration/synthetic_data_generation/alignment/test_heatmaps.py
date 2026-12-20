from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.synthetic_data_generation.alignment.heatmaps import (
    validate_line_heatmaps,
    write_line_heatmaps,
)
from tests.support.synthetic_data_generation.alignment_cases.heatmaps_fixtures import (
    _heatmaps,
)


def test_line_heatmaps_round_trip_numeric_and_png_inventory(tmp_path: Path) -> None:
    output = tmp_path / "line-heatmaps"
    source = _heatmaps()

    write_line_heatmaps(output, heatmaps=source)
    loaded = validate_line_heatmaps(output)

    assert loaded.camera_ids == ("camera-a", "camera-b", "camera-excluded")
    assert loaded.aggregate_camera_ids == ("camera-a", "camera-b")
    assert {path.name for path in output.iterdir()} == {
        "heatmaps.npz",
        "manifest.json",
        "weighted-projection.png",
        "views",
    }
    assert len(tuple((output / "views").iterdir())) == 9
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["weight_model"] == ("1/(1+(camera_range/proximity_scale)^power)")
    assert manifest["raster_reducer"] == ("per-view cell max then weighted global sum")
    assert manifest["view_count"] == 3
    assert manifest["aggregate_view_count"] == 2
    assert manifest["input_source"] == "nht_rendered_rgb"
    assert manifest["views"][0]["input_image"] == "views/view-000-input.png"
    assert manifest["coordinate_units"] == "metres"
    assert manifest["coordinate_convention"].startswith(
        "right_handed_metric_scene_ground_plane_uv"
    )
    with Image.open(output / "weighted-projection.png") as image:
        assert image.mode == "RGB"
        assert image.size == (3, 3)


def test_line_heatmap_validation_rejects_render_tampering(tmp_path: Path) -> None:
    output = tmp_path / "line-heatmaps"
    write_line_heatmaps(output, heatmaps=_heatmaps())
    tampered = output / "views/view-000-weighted-heatmap.png"
    Image.fromarray(np.zeros((3, 3, 3), dtype=np.uint8), mode="RGB").save(tampered)

    with pytest.raises(ValueError, match="disagrees with numeric evidence"):
        validate_line_heatmaps(output)


def test_line_heatmap_validation_rejects_detector_input_tampering(
    tmp_path: Path,
) -> None:
    output = tmp_path / "line-heatmaps"
    write_line_heatmaps(output, heatmaps=_heatmaps())
    tampered = output / "views/view-000-input.png"
    Image.fromarray(np.zeros((4, 6, 3), dtype=np.uint8), mode="RGB").save(tampered)

    with pytest.raises(ValueError, match="digest disagrees"):
        validate_line_heatmaps(output)


def test_line_heatmap_validation_rejects_foreign_coordinate_frame(
    tmp_path: Path,
) -> None:
    output = tmp_path / "line-heatmaps"
    write_line_heatmaps(output, heatmaps=_heatmaps())
    archive = output / "heatmaps.npz"
    with np.load(archive, allow_pickle=False) as loaded:
        arrays = {name: np.asarray(loaded[name]) for name in loaded.files}
    arrays["coordinate_units"] = np.asarray("normalized_scene_units")
    np.savez_compressed(archive, **arrays)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="coordinate_units"):
        validate_line_heatmaps(output)
