from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import pytorch_lightning as pl
import torch
from hydra import compose, initialize_config_dir

from src.tasks.court_detection.data.bundle_state import (
    deserialize_target_bundle,
    serialize_target_bundle,
)
from src.tasks.court_detection.training.lightning_module import (
    CourtDetectionLightningModule,
)
from src.utils.configuration import PathResolver, RuntimePathRoots
from tests.support.tasks.base.training.lightning_module_fixtures import (
    attach_trainer,
)
from tests.support.tasks.court_detection.training.lightning_module_fixtures import (
    _CONFIG_DIR,
    _adapter,
    _bundle,
)


def test_scope_specific_checkpoint_bundle_mismatch_is_rejected(tmp_path: Path) -> None:
    all_courts = _bundle(kp_schema="synthetic_camera_relative_kp14:gaussian_max_v1")
    target_court = _bundle(
        kp_schema="synthetic_camera_relative_kp14_target_court:gaussian_max_v1"
    )
    with initialize_config_dir(config_dir=str(_CONFIG_DIR), version_base="1.3"):
        config = compose(
            config_name="train",
            overrides=[
                f"paths.project_root={tmp_path}",
                "data/source=synthetic_court",
                "data.source.court_scope=target_court",
                "data/processing=kp",
            ],
        )

    assert deserialize_target_bundle(serialize_target_bundle(all_courts)) == all_courts
    assert target_court != all_courts
    with pytest.raises(ValueError, match="disagrees with its checkpoint snapshot"):
        CourtDetectionLightningModule(
            config,
            target_bundle=target_court,
            target_bundle_state=serialize_target_bundle(all_courts),
        )


@pytest.mark.parametrize("point_capacity", [1, 2])
def test_test_prediction_payload_flattens_every_selected_head(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    point_capacity: int,
) -> None:
    monkeypatch.delenv("TENNIS_REPRO_DIR", raising=False)
    bundle = _bundle()
    module = object.__new__(CourtDetectionLightningModule)
    pl.LightningModule.__init__(module)
    module.config = {"run": {"output_dir": "court_detection/train/test-payload/run-1"}}
    module.path_resolver = PathResolver(
        RuntimePathRoots(
            project_root=tmp_path,
            data_root=tmp_path / "data",
            checkpoint_root=tmp_path / "checkpoints",
            artifact_root=tmp_path / "artifacts",
            output_root=tmp_path / "outputs",
            cache_root=tmp_path / "cache",
            external_asset_root=tmp_path / "external",
        )
    )
    module.model_io = _adapter(bundle)
    logits = {
        "kp": torch.zeros(2, 2, 4, 5),
        "seg": torch.zeros(2, 3, 4, 5),
        "line": torch.zeros(2, 1, 4, 5),
    }
    batch = {
        "image_size": torch.tensor([[4, 5], [4, 5]], dtype=torch.long),
        "targets": {
            "kp": {
                "points_xy": torch.zeros(2, 2, point_capacity, 2),
                "point_visible": torch.ones(
                    2,
                    2,
                    point_capacity,
                    dtype=torch.bool,
                ),
                "physical_indices": torch.zeros(
                    2,
                    2,
                    point_capacity,
                    dtype=torch.long,
                ),
            }
        },
    }

    payload = module.test_prediction_payload(
        batch,
        {"logits": logits},
    )

    expected_shapes = {
        "image_size": (2, 2),
        "kp_keypoints_normalized": (2, 2, point_capacity, 2),
        "kp_scores": (2, 2, point_capacity),
        "kp_valid": (2, 2, point_capacity),
        "kp_heatmaps": (2, 2, 4, 5),
        "seg_mask": (2, 4, 5),
        "seg_logits": (2, 3, 4, 5),
        "line_probability": (2, 1, 4, 5),
        "line_logits": (2, 1, 4, 5),
    }
    assert set(payload) == set(expected_shapes)
    assert all(isinstance(value, np.ndarray) for value in payload.values())
    assert {key: value.shape for key, value in payload.items()} == expected_shapes
    np.testing.assert_array_equal(payload["image_size"], [[4, 5], [4, 5]])
    np.testing.assert_array_equal(payload["kp_heatmaps"], np.zeros((2, 2, 4, 5)))
    np.testing.assert_array_equal(payload["seg_logits"], np.zeros((2, 3, 4, 5)))
    np.testing.assert_array_equal(payload["line_logits"], np.zeros((2, 1, 4, 5)))

    _trainer = attach_trainer(module)
    module._reset_test_prediction_buffer()
    module.collect_test_predictions(batch, {"logits": logits})
    saved = module.save_test_predictions()

    assert saved == (
        tmp_path
        / "outputs/court_detection/train/test-payload/run-1/predictions/pred_test.npz"
    )
    with np.load(saved, allow_pickle=False) as archive:
        assert set(archive.files) == {*expected_shapes, "scene_ids"}
        assert {key: archive[key].shape for key in expected_shapes} == expected_shapes
        np.testing.assert_array_equal(
            archive["scene_ids"],
            ["sample_000000", "sample_000001"],
        )
