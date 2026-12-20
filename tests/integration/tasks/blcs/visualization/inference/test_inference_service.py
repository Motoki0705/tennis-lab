from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from src.tasks.base.generate_dataset import (
    CourtKeypointContractMismatchError,
    build_physical_court_provenance,
)
from src.tasks.blcs.model_io import BLCSTrajectoryPrediction
from tests.support.tasks.blcs.visualization.inference.inference_service_fixtures import (
    SINGLE_FORMS,
    _build_dataset,
    _service,
    _single_checkpoint,
    _trajectory_config,
    _write_checkpoint,
    _write_form,
)


def test_catalog_rejects_unmigrated_model_contract_with_reason(tmp_path: Path) -> None:
    (tmp_path / "data").mkdir()
    config = _trajectory_config(name="blcs_multiview_axial", selector="physical_v1")
    del config["model"]["physics_head"]
    _write_checkpoint(tmp_path / "ckpt/blcs/unmigrated.ckpt", config)
    entry = _service(tmp_path).catalog()["checkpoints"][0]
    assert entry["runnable"] is False
    assert "physics_head" in entry["unavailable_reason"]


def test_catalog_reports_unreadable_checkpoint_without_failing(tmp_path: Path) -> None:
    _build_dataset(tmp_path)
    broken = tmp_path / "ckpt" / "blcs" / "broken.ckpt"
    broken.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"not_hyper_parameters": True}, broken)
    entry = _service(tmp_path).catalog()["checkpoints"][0]
    assert entry["runnable"] is False
    assert entry["unavailable_reason"]


def test_catalog_reports_missing_roots(tmp_path: Path) -> None:
    (tmp_path / "data" / "blcs").mkdir(parents=True)
    service = _service(tmp_path)
    roots = service.catalog()["roots"]
    assert roots == [
        {"id": "outputs", "path": str(tmp_path / "outputs"), "exists": False},
        {"id": "checkpoints", "path": str(tmp_path / "ckpt"), "exists": False},
    ]


def test_scenes_listing_and_ground_truth(tmp_path: Path) -> None:
    _build_dataset(tmp_path)
    service = _service(tmp_path)
    default = service.scenes(form="single_object_broadcast")
    assert default["split"] == "test"
    assert default["total"] == 2
    assert default["scenes"][0]["num_cameras"] == 2
    assert default["scenes"][0]["num_balls"] == 1

    multi = service.scenes(form="multi_object")
    assert multi["split"] == "test"
    assert multi["scenes"][0]["num_balls"] == 2

    single = service.scene(form="single_object", scene_id="scene_000000")
    assert single["frame_count"] == 6
    assert single["gt"]["tracks"] == 1
    assert len(single["gt"]["positions"]) == 18
    assert single["gt"]["active"] == [1] * 6

    multi_scene = service.scene(form="multi_object", scene_id="scene_000000")
    assert multi_scene["gt"]["tracks"] == 2
    assert len(multi_scene["gt"]["positions"]) == 6 * 2 * 3
    assert multi_scene["gt"]["active"] == [1, 1] * 5 + [1, 0]


def test_scene_rejects_path_traversal_and_unknown_form(tmp_path: Path) -> None:
    _build_dataset(tmp_path)
    service = _service(tmp_path)
    with pytest.raises(ValueError, match="Unknown scene form"):
        service.scenes(form="does_not_exist")
    with pytest.raises(ValueError, match="single 'scene_"):
        service.scene(form="single_object", scene_id="../scene_000000")
    with pytest.raises(FileNotFoundError, match="Scene directory is missing"):
        service.scene(form="single_object", scene_id="scene_999999")


class _StubTrajectoryPredictor:
    """Return a zero trajectory in physical metres for orchestration tests."""

    def __init__(self) -> None:
        self.calls = 0

    def predict_scene(
        self,
        scene: dict[str, Any],
        cameras: list[int],
        *,
        denormalize: bool,
    ) -> BLCSTrajectoryPrediction:
        del cameras, denormalize
        frames = int(np.asarray(scene["cameras"][0]["ball_uv"]).shape[0])
        self.calls += 1
        return BLCSTrajectoryPrediction(
            position=torch.zeros(1, frames, 3),
            velocity=None,
            court_reference_provenance=(build_physical_court_provenance(),),
            coordinates_in_metres=True,
        )


def test_infer_trajectory_windowed_single_object(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _build_dataset(tmp_path)
    reference = _single_checkpoint(tmp_path)
    service = _service(tmp_path, device="cpu")
    stub = _StubTrajectoryPredictor()
    monkeypatch.setattr(service, "_predictor", lambda *a, **k: stub)
    response = service.infer(
        checkpoint=reference,
        form="single_object",
        scene_id="scene_000000",
        cameras=[0],
        window=4,
    )
    assert stub.calls == 2
    assert response["frames"] == 6
    assert response["prediction"]["tracks"] == 1
    assert response["prediction"]["presence"] is None
    assert len(response["prediction"]["positions"]) == 18
    assert set(response["metrics"]) == {
        "trajectory_rmse_m",
        "trajectory_mean_m",
        "trajectory_p95_m",
    }
    assert response["device"] == "cpu"
    assert response["cameras"] == [0]
    assert response["warnings"] == []
    # The GPU queue worker serialises with allow_nan=False.
    json.dumps(response, allow_nan=False)


@pytest.mark.parametrize(
    "form",
    SINGLE_FORMS,
)
def test_every_single_form_loads_as_a_scene(tmp_path: Path, form: str) -> None:
    _build_dataset(tmp_path)
    payload = _service(tmp_path).scene(form=form, scene_id="scene_000000")
    assert payload["gt"]["tracks"] == 1
    assert payload["gt"]["frames"] == 6
    assert len(payload["cameras"]) == 6


def test_camera_view_v2_form_is_rejected_on_scene_load(tmp_path: Path) -> None:
    _write_form(
        tmp_path / "data",
        "single_object_camera_view_v2",
        scene_ids=["scene_000000"],
        num_cameras=4,
        num_balls=1,
        frames=6,
        court_keypoint_selector="camera_view_v2",
    )
    with pytest.raises(CourtKeypointContractMismatchError):
        _service(tmp_path).scene(
            form="single_object_camera_view_v2", scene_id="scene_000000"
        )
