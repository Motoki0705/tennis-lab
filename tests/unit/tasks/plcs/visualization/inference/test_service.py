"""Unit tests for the PLCS inference-UI scene catalog and request validation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

from src.tasks.plcs.visualization.inference.service import (
    InferenceService,
    PredictionRequest,
    SceneCatalogError,
    ground_truth_world_joints,
    window_scene,
    yaw_error_degrees,
)
from tests.support.tasks.plcs.visualization.inference.service_fixtures import (
    _make_service,
)


def _write_checkpoint(
    checkpoint_root: Path,
    run: str,
    *,
    model_name: str,
    selector: str,
    input_profile: str | None,
    scene_dir: str,
    max_views: int | None = None,
    max_seq_len: int | None = None,
    num_queries: int | None = None,
    view_range: tuple[int, int] | None = None,
    camera_candidates: list[int] | None = None,
) -> str:
    model: dict[str, object] = {"name": model_name}
    if input_profile is not None:
        model["io"] = {"input_profile": input_profile}
    if max_views is not None:
        model["max_views"] = max_views
    if max_seq_len is not None:
        model["max_seq_len"] = max_seq_len
    if num_queries is not None:
        model["num_queries"] = num_queries
    data: dict[str, object] = {"scene_dir": scene_dir}
    if view_range is not None:
        data["num_views_range"] = list(view_range)
    if camera_candidates is not None:
        data["camera_candidates"] = list(camera_candidates)
    config = {
        "model": model,
        "court_keypoints": {"selector": selector},
        "data": data,
    }
    checkpoint = (
        checkpoint_root / run / "logs" / "version_0" / "checkpoints" / "best.ckpt"
    )
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"")
    (checkpoint.parent.parent / "hparams.yaml").write_text(
        yaml.safe_dump({"config": config}), encoding="utf-8"
    )
    return f"{run}/logs/version_0/checkpoints/best.ckpt"


def _request(checkpoint: str, **overrides: object) -> PredictionRequest:
    payload: dict[str, object] = {
        "checkpoint": checkpoint,
        "family": "single_object",
        "scene": "scene_000000",
        "cameras": (0, 1, 2, 3),
        "reference_camera_id": None,
        "window_start": 0,
        "window_length": 256,
        "canonical_pose_source": "prediction",
        "device": "cpu",
    }
    payload.update(overrides)
    return PredictionRequest(**payload)  # type: ignore[arg-type]


def _axial_checkpoint(service: InferenceService, checkpoint_root: Path) -> str:
    return _write_checkpoint(
        checkpoint_root,
        "run_axial",
        model_name="plcs_multiview_axial",
        selector="physical_v1",
        input_profile="multiview",
        scene_dir="plcs/single_object",
        max_views=4,
        max_seq_len=256,
    )


def test_resolve_request_accepts_valid_settings(tmp_path: Path) -> None:
    service, checkpoint_root = _make_service(tmp_path)
    checkpoint = _axial_checkpoint(service, checkpoint_root)
    resolved = service._resolve_request(_request(checkpoint))
    assert resolved["cameras"] == (0, 1, 2, 3)
    assert resolved["reference_camera_id"] is None
    assert resolved["window_start"] == 0
    assert resolved["window_length"] == 256
    assert resolved["scene_id"] == "scene_000000"


def test_resolve_request_rejects_invalid_settings(tmp_path: Path) -> None:
    service, checkpoint_root = _make_service(tmp_path)
    checkpoint = _axial_checkpoint(service, checkpoint_root)
    with pytest.raises(SceneCatalogError, match="out of range"):
        service._resolve_request(_request(checkpoint, cameras=(0, 1, 2, 9)))
    with pytest.raises(SceneCatalogError, match="distinct"):
        service._resolve_request(_request(checkpoint, cameras=(0, 0, 1)))
    with pytest.raises(SceneCatalogError, match="reference_camera_id"):
        service._resolve_request(_request(checkpoint, reference_camera_id="camera_9"))
    with pytest.raises(SceneCatalogError, match="max_seq_len"):
        service._resolve_request(_request(checkpoint, window_length=257))
    with pytest.raises(SceneCatalogError, match="num_frames"):
        service._resolve_request(_request(checkpoint, window_start=400))
    with pytest.raises(SceneCatalogError, match="num_frames"):
        service._resolve_request(
            _request(checkpoint, window_start=300, window_length=201)
        )
    with pytest.raises(SceneCatalogError, match="canonical_pose_source"):
        service._resolve_request(_request(checkpoint, canonical_pose_source="nope"))


def test_physical_checkpoint_rules(tmp_path: Path) -> None:
    service, checkpoint_root = _make_service(tmp_path)
    checkpoint = _write_checkpoint(
        checkpoint_root,
        "run_phys",
        model_name="plcs_multiview_axial",
        selector="physical_v1",
        input_profile="multiview",
        scene_dir="plcs/single_object",
        max_views=3,
    )
    with pytest.raises(SceneCatalogError, match="at most"):
        service._resolve_request(
            _request(
                checkpoint,
                family="single_object",
                cameras=(0, 1, 2, 3),
                reference_camera_id=None,
            )
        )
    with pytest.raises(SceneCatalogError, match="physical_v1"):
        service._resolve_request(
            _request(
                checkpoint,
                family="single_object",
                cameras=(0, 1),
                reference_camera_id="camera_0",
            )
        )
    resolved = service._resolve_request(
        _request(
            checkpoint,
            family="single_object",
            cameras=(0, 1, 2),
            reference_camera_id=None,
            window_length=300,
        )
    )
    assert resolved["reference_camera_id"] is None
    assert resolved["window_length"] == 300


def test_predict_rejects_cross_family_and_unknown_scene(tmp_path: Path) -> None:
    service, checkpoint_root = _make_service(tmp_path)
    checkpoint = _axial_checkpoint(service, checkpoint_root)
    with pytest.raises(SceneCatalogError, match="unknown scene family"):
        service.predict(_request(checkpoint, family="multi_object"))
    with pytest.raises(SceneCatalogError, match="not listed"):
        service.predict(_request(checkpoint, scene="scene_099999"))


def test_yaw_error_degrees_matches_known_angles() -> None:
    gt = np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    pred = np.asarray([[1.0, 0.0], [1.0, 0.0]], dtype=np.float32)
    error = yaw_error_degrees(gt, pred)
    assert error is not None
    assert error.shape == (2,)
    assert error[0] == pytest.approx(0.0, abs=1e-6)
    assert error[1] == pytest.approx(90.0, abs=1e-4)
    assert yaw_error_degrees(None, pred) is None


def test_ground_truth_joints_requires_coco17() -> None:
    joints: np.ndarray = np.zeros((4, 17, 3), dtype=np.float32)
    assert ground_truth_world_joints({"human_kp_3d": joints}).shape == (4, 17, 3)
    with pytest.raises(SceneCatalogError, match="human_kp_3d"):
        ground_truth_world_joints({})
    with pytest.raises(SceneCatalogError, match="17,3"):
        ground_truth_world_joints(
            {"human_kp_3d": np.zeros((4, 52, 3), dtype=np.float32)}
        )


def _synthetic_scene(frames: int, cameras: int) -> dict[str, object]:
    return {
        "meta": {"num_frames": frames, "fps": 120.0},
        "position": np.zeros((frames, 3), dtype=np.float32),
        "rotation": np.tile(np.asarray([[1.0, 0.0]], dtype=np.float32), (frames, 1)),
        "canonical_pose_3d": np.zeros((frames, 73, 3), dtype=np.float32),
        "human_kp_3d": np.zeros((frames, 17, 3), dtype=np.float32),
        "num_cameras": cameras,
        "num_persons": 1,
        "court_keypoint_contract": None,
        "court_keypoint_validation": None,
        "cameras": [
            {
                "params": {},
                "human_kp_uv": np.zeros((frames, 17, 2), dtype=np.float32),
                "human_kp_vis": np.ones((frames, 17), dtype=bool),
                "human_visibility_ratio": 1.0,
                "court_kp_uv": np.zeros((frames, 20, 2), dtype=np.float32),
                "court_kp_vis": np.ones((frames, 20), dtype=bool),
                "court_visibility_count": 20.0,
                "court_view": None,
            }
            for _ in range(cameras)
        ],
    }


def test_window_scene_slices_every_track() -> None:
    scene = _synthetic_scene(frames=10, cameras=3)
    windowed = window_scene(scene, 2, 4)
    assert windowed["position"].shape == (4, 3)
    assert windowed["canonical_pose_3d"].shape == (4, 73, 3)
    assert windowed["human_kp_3d"].shape == (4, 17, 3)
    assert windowed["meta"]["num_frames"] == 4
    assert len(windowed["cameras"]) == 3
    assert windowed["cameras"][0]["human_kp_uv"].shape == (4, 17, 2)
    assert windowed["cameras"][0]["court_kp_uv"].shape == (4, 20, 2)
