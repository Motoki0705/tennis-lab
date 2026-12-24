"""Calibration-aware pose-safe Court processing geometry."""

from __future__ import annotations

from dataclasses import replace
from functools import cache
from pathlib import Path

import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir
from numpy.typing import NDArray
from PIL import Image

from src.synthetic_data_generation.dataset.contracts import TargetCourtBinding
from src.synthetic_data_generation.scene_contract import RigidTransform, SceneCamera
from src.tasks.court_detection.configuration import CourtAugmentationConfig
from src.tasks.court_detection.data.contracts import (
    CourtInstance2D,
    CourtKeypointChannels,
    CourtPoseAuthority,
    CourtRawSample,
    CourtSampleMetadata,
)
from src.tasks.court_detection.data.processing.geometry import CourtProcessingGeometry
from src.tasks.court_detection.geometry.pose import (
    build_pose_target,
    canonical_semantic_court_points,
    project_canonical_points,
    semantic_in_front_mask,
    validate_projection_round_trip,
)

_CONFIG_DIR = Path(__file__).resolve().parents[6] / "src/tasks/court_detection/configs"


def _authority() -> CourtPoseAuthority:
    center = np.asarray((0.0, -30.0, 12.0), dtype=np.float64)
    forward = -center / np.linalg.norm(center)
    right = np.cross(forward, np.asarray((0.0, 0.0, 1.0)))
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = np.column_stack((right, down, forward))
    transform[:3, 3] = center
    return CourtPoseAuthority(
        source_schema="canonical_court_dataset_v3",
        camera=SceneCamera(
            camera_id="camera",
            source_frame_index=0,
            width=640,
            height=480,
            intrinsics=(500.0, 0.0, 319.5, 0.0, 500.0, 239.5, 0.0, 0.0, 1.0),
            camera_to_scene=RigidTransform.from_matrix(transform),
            image_path="generated/camera.png",
        ),
        target_court=TargetCourtBinding(
            court_instance_id="court",
            candidate_id="candidate",
            scene_from_court=RigidTransform.identity(),
            selection_seed=779,
        ),
    )


@cache
def _pose_safe_config() -> CourtAugmentationConfig:
    with initialize_config_dir(config_dir=str(_CONFIG_DIR), version_base="1.3"):
        config = compose(
            config_name="train",
            overrides=[
                "data/source=synthetic_court",
                "data.source.court_scope=target_court",
                "data/processing=kp",
                "data/augmentation=pose_safe",
                "loss.pose.enabled=true",
                "loss.pose.translation_weight=1.0",
                "loss.pose.rotation_weight=1.0",
                "loss.pose.focal_weight=1.0",
            ],
        )
    return CourtAugmentationConfig.from_mapping(config.data.augmentation)


def _raw_pose_sample(*, image: Image.Image | None = None) -> CourtRawSample:
    authority = _authority()
    source_target = build_pose_target(authority)
    points = project_canonical_points(
        source_target,
        canonical_semantic_court_points(source_target),
    ).float()
    return CourtRawSample(
        sample_id="sample",
        image=Image.new("RGB", (640, 480)) if image is None else image,
        keypoint_channels=CourtKeypointChannels(
            channel_names=tuple(f"kp_{index}" for index in range(14)),
            points_xy=points.unsqueeze(1),
            point_visible=torch.ones(14, 1, dtype=torch.bool),
            physical_indices=torch.arange(14).view(14, 1),
            horizontal_flip_permutation=tuple(range(14)),
        ),
        court_instances=(
            CourtInstance2D(
                court_instance_id="court",
                physical_indices=torch.arange(14),
                points_xy=points,
                point_in_front=torch.ones(14, dtype=torch.bool),
                point_visible=torch.ones(14, dtype=torch.bool),
            ),
        ),
        metadata=CourtSampleMetadata(
            source_kind="synthetic_court",
            source_schema="canonical_court_dataset_v3",
            source_sample_id="sample",
            scene_id="scene",
            provenance={},
        ),
        pose_authority=authority,
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_transform_points_preserves_floating_input_dtype(dtype: torch.dtype) -> None:
    points = torch.tensor([[[1.25, 2.5], [3.75, 4.0]]], dtype=dtype)
    matrix = torch.tensor(
        [[2.0, 0.0, 3.0], [0.0, 0.5, -1.0], [0.0, 0.0, 1.0]],
        dtype=torch.float64,
    )

    transformed = CourtProcessingGeometry._transform_points(points, matrix)

    assert transformed.dtype == dtype
    torch.testing.assert_close(
        transformed,
        torch.tensor([[[5.5, 0.25], [10.5, 1.0]]], dtype=dtype),
    )


def test_transform_points_preserves_001588_large_coordinate_precision() -> None:
    points = torch.tensor(
        [[[387122.0463825724, 48177.58336823048]]],
        dtype=torch.float64,
    )
    scale = 256.0 / 959.0
    offset_y = (256.0 - 539.0 * scale) * 0.5
    matrix = torch.tensor(
        [[scale, 0.0, 0.0], [0.0, scale, offset_y], [0.0, 0.0, 1.0]],
        dtype=torch.float64,
    )

    transformed = CourtProcessingGeometry._transform_points(points, matrix)

    torch.testing.assert_close(
        transformed[0, 0],
        torch.tensor(
            [103340.19173507667, 12916.810575878],
            dtype=torch.float64,
        ),
        rtol=0.0,
        atol=1.0e-9,
    )
    rounded_source = CourtProcessingGeometry._transform_points(points.float(), matrix)
    assert float(torch.max(torch.abs(transformed - rounded_source.double()))) > 4.0e-3


@pytest.mark.parametrize(
    ("points", "matrix", "error", "message"),
    [
        (
            torch.tensor([[1, 2]], dtype=torch.long),
            torch.eye(3),
            TypeError,
            "floating dtype",
        ),
        (
            torch.tensor([1.0, 2.0]),
            torch.eye(3),
            ValueError,
            "shape",
        ),
        (
            torch.tensor([[1.0, 2.0]]),
            torch.eye(2),
            ValueError,
            "matrix",
        ),
        (
            torch.tensor([[1.0, 2.0]]),
            torch.eye(3, device="meta"),
            ValueError,
            "device",
        ),
    ],
)
def test_transform_points_rejects_invalid_contracts(
    points: torch.Tensor,
    matrix: torch.Tensor,
    error: type[Exception],
    message: str,
) -> None:
    with pytest.raises(error, match=message):
        CourtProcessingGeometry._transform_points(points, matrix)


def test_pose_safe_geometry_resizes_without_redundant_square_letterbox() -> None:
    raw = _raw_pose_sample()
    geometry = CourtProcessingGeometry(
        _pose_safe_config(),
        is_train=True,
        require_pose=True,
    )

    plan = geometry.sample(raw)
    transformed = geometry.apply(raw, dense_targets={}, plan=plan)

    assert plan.output_size_hw == (192, 256)
    assert plan.content_size_hw == (192, 256)
    torch.testing.assert_close(plan.matrix[0, 0], plan.matrix[1, 1])
    assert transformed.image_tensor.shape == (3, 192, 256)
    torch.testing.assert_close(
        transformed.image_size,
        torch.tensor([192, 256], dtype=torch.long),
    )
    torch.testing.assert_close(
        transformed.content_size_hw,
        torch.tensor([192, 256], dtype=torch.long),
    )
    assert transformed.pose_target is not None
    assert transformed.keypoint_channels is not None
    target = transformed.pose_target
    assert float(target.intrinsics[0, 0]) == 200.0
    assert float(target.intrinsics[1, 1]) == 200.0
    assert float(target.intrinsics[1, 2]) == pytest.approx(95.8, abs=1.0e-5)
    validate_projection_round_trip(
        target,
        transformed.keypoint_channels.points_xy[:, 0],
        semantic_in_front=semantic_in_front_mask(
            target,
            transformed.court_instances[0],
        ),
    )


def test_pose_safe_geometry_adds_only_minimal_patch_alignment() -> None:
    config = replace(_pose_safe_config(), train_scales=(250,), val_short_side=250)
    geometry = CourtProcessingGeometry(config, is_train=True, require_pose=True)

    plan = geometry._sample_once((640, 480))

    assert plan.output_size_hw == (192, 256)
    assert plan.content_size_hw == (188, 250)
    assert plan.matrix[0, 0] == pytest.approx(250.0 / 640.0)
    assert plan.matrix[1, 1] == pytest.approx(250.0 / 640.0)


@pytest.mark.parametrize("is_train", [False, True])
@pytest.mark.parametrize("require_pose", [False, True])
@pytest.mark.parametrize(
    ("source_size", "content_size", "output_size"),
    [
        ((1920, 1080), (288, 512), (288, 512)),
        ((1000, 667), (342, 512), (352, 512)),
        ((667, 1000), (512, 342), (512, 352)),
    ],
)
def test_long_side_geometry_does_not_depend_on_pose_labels_or_split(
    is_train: bool,
    require_pose: bool,
    source_size: tuple[int, int],
    content_size: tuple[int, int],
    output_size: tuple[int, int],
) -> None:
    config = replace(_pose_safe_config(), train_scales=(512,), val_short_side=512)
    geometry = CourtProcessingGeometry(
        config, is_train=is_train, require_pose=require_pose
    )

    plan = geometry._sample_once(source_size)

    assert plan.content_size_hw == content_size
    assert plan.output_size_hw == output_size
    assert not plan.horizontal_flipped
    scale = 512.0 / max(source_size)
    torch.testing.assert_close(
        plan.matrix,
        torch.diag(torch.tensor([scale, scale, 1.0], dtype=torch.float64)),
    )


def test_real_image_uses_pose_safe_geometry_without_requiring_pose_authority() -> None:
    raw = replace(_raw_pose_sample(), pose_authority=None)
    config = replace(_pose_safe_config(), train_scales=(512,), val_short_side=512)
    geometry = CourtProcessingGeometry(config, is_train=False, require_pose=False)

    transformed = geometry.apply(raw, dense_targets={})

    assert transformed.pose_target is None
    assert transformed.image_tensor.shape == (3, 384, 512)
    assert transformed.keypoint_channels is not None
    assert raw.keypoint_channels is not None
    torch.testing.assert_close(
        transformed.keypoint_channels.points_xy,
        raw.keypoint_channels.points_xy * 0.8,
    )


def test_pose_safe_geometry_marks_patch_alignment_as_invalid_content() -> None:
    config = replace(_pose_safe_config(), train_scales=(250,), val_short_side=250)
    geometry = CourtProcessingGeometry(config, is_train=True, require_pose=True)

    plan = geometry._sample_once((640, 480))

    assert plan.content_size_hw is not None
    content_height, content_width = plan.content_size_hw
    output_height, output_width = plan.output_size_hw
    assert output_height >= content_height
    assert output_width >= content_width
    assert output_height - content_height == 4
    assert output_width - content_width == 6
    assert output_height % config.patch_size == 0
    assert output_width % config.patch_size == 0


def test_pose_safe_patch_alignment_is_replicate_filled_before_model_input() -> None:
    columns: NDArray[np.uint8] = np.arange(640, dtype=np.uint8)[None, :]
    rows: NDArray[np.uint8] = np.arange(480, dtype=np.uint8)[:, None]
    image_array = np.stack(
        (
            np.broadcast_to(columns, (480, 640)),
            np.broadcast_to(rows, (480, 640)),
            np.full((480, 640), 127, dtype=np.uint8),
        ),
        axis=-1,
    )
    config = replace(_pose_safe_config(), train_scales=(250,), val_short_side=250)
    geometry = CourtProcessingGeometry(config, is_train=False, require_pose=True)
    raw = _raw_pose_sample(image=Image.fromarray(image_array, mode="RGB"))
    plan = geometry._sample_once(raw.image.size)

    transformed = geometry.apply(raw, dense_targets={}, plan=plan)

    assert plan.content_size_hw == (188, 250)
    image_tensor = transformed.image_tensor
    torch.testing.assert_close(
        image_tensor[:, :188, 250:],
        image_tensor[:, :188, 249:250].expand(-1, -1, 6),
    )
    torch.testing.assert_close(
        image_tensor[:, 188:, :],
        image_tensor[:, 187:188, :].expand(-1, 4, -1),
    )
