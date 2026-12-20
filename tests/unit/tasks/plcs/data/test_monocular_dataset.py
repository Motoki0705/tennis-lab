"""Unit tests for monocular PLCS SceneDataset, calibration noise, and batch collation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from omegaconf import open_dict

from src.tasks.plcs.configuration import PLCSTrainingConfig
from src.tasks.plcs.data.dataset import SceneDataset
from src.tasks.plcs.geometry import (
    CAMERA_FEATURE_DIM,
    cliff_and_local_pose_to_world_coco17,
    world_coco17_to_cliff_and_local_pose,
)
from tests.support.tasks.plcs.data.monocular_dataset_fixtures import (
    _compose_monocular_config,
    _write_mixed_synthetic_dataset,
)


def test_monocular_dataset_clean_and_augmented_calibration_contract(
    tmp_path: Path,
) -> None:
    _write_mixed_synthetic_dataset(tmp_path)
    cfg = _compose_monocular_config(tmp_path)
    runtime = PLCSTrainingConfig.from_config(cfg)
    assert runtime.model.input_profile == "monocular"
    assert runtime.data.values["mode"] == "monocular_sequence"

    clean_ds = SceneDataset(
        scene_dir=runtime.data.scene_dir,
        split_file="val.txt",
        config=runtime.raw,
        seed=7,
        augment=False,
    )
    sample_clean = clean_ds[0]
    assert sample_clean["human_kp"].shape[0] == 1  # single monocular view
    seq_len = int(sample_clean["human_kp"].shape[1])
    assert sample_clean["bbx_xys"].shape == (1, seq_len, 3)
    assert sample_clean["frame_observed"].shape == (1, seq_len)
    assert sample_clean["kp2d_norm"].shape == (1, seq_len, 17, 3)
    assert sample_clean["cliffcam"].shape == (1, seq_len, 3)
    assert sample_clean["cam_feat"].shape == (1, seq_len, CAMERA_FEATURE_DIM)
    # Without augmentation, input camera parameters equal exact ground-truth calibration.
    torch.testing.assert_close(sample_clean["camera_R_in"], sample_clean["camera_R"])
    torch.testing.assert_close(sample_clean["camera_C_in"], sample_clean["camera_C"])
    torch.testing.assert_close(sample_clean["camera_f_in"], sample_clean["camera_f"])

    # Clean sample supports exact CLIFF + camera extrinsics round-trip to human_kp_3d!
    pred_cam, local_pose = world_coco17_to_cliff_and_local_pose(
        sample_clean["human_kp_3d"].unsqueeze(0),
        sample_clean["bbx_xys"],
        R_w2c=sample_clean["camera_R_in"],
        C_w=sample_clean["camera_C_in"],
        fx=sample_clean["camera_f_in"],
        fy=sample_clean["camera_f_in"],
        cx0=sample_clean["camera_cx_in"],
        cy0=sample_clean["camera_cy_in"],
    )
    reconstructed_3d = cliff_and_local_pose_to_world_coco17(
        pred_cam,
        local_pose,
        sample_clean["bbx_xys"],
        R_w2c=sample_clean["camera_R_in"],
        C_w=sample_clean["camera_C_in"],
        fx=sample_clean["camera_f_in"],
        fy=sample_clean["camera_f_in"],
        cx0=sample_clean["camera_cx_in"],
        cy0=sample_clean["camera_cy_in"],
    )
    torch.testing.assert_close(
        reconstructed_3d[0], sample_clean["human_kp_3d"], atol=1e-5, rtol=1e-5
    )

    # With augmentation enabled, camera_*_in is perturbed while GT camera_* stays true,
    # and two datasets with the same seed produce bit-identical augmented samples.
    aug_ds_a = SceneDataset(
        scene_dir=runtime.data.scene_dir,
        split_file="train.txt",
        config=runtime.raw,
        seed=123,
        augment=True,
    )
    aug_ds_b = SceneDataset(
        scene_dir=runtime.data.scene_dir,
        split_file="train.txt",
        config=runtime.raw,
        seed=123,
        augment=True,
    )
    torch.manual_seed(999)
    aug_a = aug_ds_a[0]
    torch.manual_seed(999)
    aug_b = aug_ds_b[0]
    torch.testing.assert_close(aug_a["bbx_xys"], aug_b["bbx_xys"])
    torch.testing.assert_close(aug_a["camera_R_in"], aug_b["camera_R_in"])
    assert not torch.allclose(aug_a["camera_R_in"], aug_a["camera_R"])
    assert not torch.allclose(aug_a["camera_C_in"], aug_a["camera_C"])


def test_false_positive_joints_do_not_fabricate_bbox_on_unobserved_frames(
    tmp_path: Path,
) -> None:
    """Synthetic false-positive 2D keypoints must never create bboxes or bridge AR(1) gaps."""
    _write_mixed_synthetic_dataset(tmp_path)
    cfg = _compose_monocular_config(tmp_path)
    with open_dict(cfg):
        cfg.data.augmentation.false_positive.enabled = True
        cfg.data.augmentation.false_positive.prob = 1.0
        cfg.data.augmentation.false_positive.human_prob_absent = 1.0
        cfg.data.augmentation.false_positive.human_prob_after_dropout = 1.0
        cfg.data.augmentation.visibility_dropout.enabled = False
        cfg.data.augmentation.burst_dropout.enabled = False
        cfg.data.augmentation.edge_degradation.enabled = False

    ds = SceneDataset(
        scene_dir=Path(cfg.paths.data_root) / cfg.data.scene_dir,
        split_file="train.txt",
        config=cfg,
        seed=42,
        augment=True,
    )
    raw = ds._load_base_sample(0) if hasattr(ds, "_load_base_sample") else None
    del raw

    # Construct a base sample with a clean missing gap on frames 4..7 and inject FPs via augment_sample.
    clean_ds = SceneDataset(
        scene_dir=Path(cfg.paths.data_root) / cfg.data.scene_dir,
        split_file="train.txt",
        config=cfg,
        seed=42,
        augment=False,
    )
    base_sample = clean_ds[0]
    base_sample["human_vis"][:, 4:8, :] = False
    base_sample["human_kp"][:, 4:8, :, :] = 0.0

    augmented = ds.augment_sample(base_sample)
    # Even though false_positive flips human_vis True on frames 4..7, frame_observed & bbx_xys
    # come from pre-FP visibility, so frames 4..7 stay strictly unobserved!
    assert bool(augmented["human_vis"][:, 4:8, :].any())
    assert not bool(augmented["frame_observed"][:, 4:8].any())
    torch.testing.assert_close(
        augmented["bbx_xys"][:, 4:8], torch.zeros_like(augmented["bbx_xys"][:, 4:8])
    )
    torch.testing.assert_close(
        augmented["cliffcam"][:, 4:8], torch.zeros_like(augmented["cliffcam"][:, 4:8])
    )
    torch.testing.assert_close(
        augmented["kp2d_norm"][:, 4:8],
        torch.zeros_like(augmented["kp2d_norm"][:, 4:8]),
    )


def test_missing_human_kp_3d_rejected_instead_of_reinterpreting_coco17_as_smplh(
    tmp_path: Path,
) -> None:
    """Scenes lacking human_kp_3d must fail loudly rather than indexing 17-joint canonical_pose_3d as SMPL-H."""
    from src.tasks.plcs.data.targets import build_coco17_world_targets

    with pytest.raises(ValueError, match=">=22 joints"):
        build_coco17_world_targets(
            {
                "canonical_pose_3d": np.ones((4, 17, 3), dtype=np.float32),
                "position": np.zeros((4, 3), dtype=np.float32),
                "rotation": np.tile(np.array([[1.0, 0.0]], dtype=np.float32), (4, 1)),
            }
        )

    dataset_dir = _write_mixed_synthetic_dataset(tmp_path)
    (dataset_dir / "scenes" / "scene_000000" / "human_kp_3d.npy").unlink()
    cfg = _compose_monocular_config(tmp_path)
    ds = SceneDataset(
        scene_dir=dataset_dir,
        split_file="val.txt",
        config=cfg,
        seed=0,
        augment=False,
    )
    with pytest.raises(ValueError, match="human_kp_3d"):
        _ = ds[0]
