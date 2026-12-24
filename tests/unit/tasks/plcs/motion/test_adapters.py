"""Source-adapter tests for the ACCAD motion producer."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from src.tasks.plcs.generate_dataset.sampling.motion_source import PLCSMotionClip
from src.tasks.plcs.motion import place_motion_on_court
from src.tasks.plcs.motion.sources import AccadCoco17Adapter
from src.utils.geometry.rotation_conversions import axis_angle_to_matrix

_REGRESSOR_VERTEX_OF_JOINT = {11: 0, 12: 1}  # COCO left hip, right hip


class _RigidSmplh:
    """SMPL-H reduced to what places the body: ``R (x - J0) + J0 + transl``.

    The body leans on no other joint, so every vertex follows the root. Its rest
    pose is Y-up and faces +Z, like SMPL-H.
    """

    num_betas = 16
    pelvis_rest = torch.tensor([0.002, -0.24, 0.03])

    def __call__(self, **kwargs: object) -> SimpleNamespace:
        transl = torch.as_tensor(kwargs["transl"])
        rotation = axis_angle_to_matrix(torch.as_tensor(kwargs["global_orient"]))
        rest = torch.zeros((6890, 3)) + self.pelvis_rest
        rest[0] += torch.tensor([0.1, -0.08, 0.0])
        rest[1] += torch.tensor([-0.1, -0.08, 0.0])
        posed = torch.einsum("tij,vj->tvi", rotation, rest - self.pelvis_rest)
        pelvis = self.pelvis_rest + transl
        return SimpleNamespace(
            vertices=posed + pelvis[:, None],
            joints=pelvis[:, None].repeat(1, 52, 1),
        )


def _rigid_adapter(tmp_path: Path) -> AccadCoco17Adapter:
    adapter = AccadCoco17Adapter(
        smplh_model_path=tmp_path / "SMPLH_NEUTRAL.pkl",
        coco17_regressor_path=tmp_path / "regressor.pt",
        device="cpu",
    )
    adapter._models["neutral"] = _RigidSmplh()
    regressor = torch.zeros((17, 6890), dtype=torch.float32)
    for joint, vertex in _REGRESSOR_VERTEX_OF_JOINT.items():
        regressor[joint, vertex] = 1.0
    adapter._regressor = regressor
    return adapter


def _capture(
    tmp_path: Path, pelvis: np.ndarray, heading_rad: np.ndarray
) -> PLCSMotionClip:
    """AMASS arrays of an upright body with a known pelvis path and heading."""
    stand_up = Rotation.from_euler("x", 90, degrees=True)
    poses: np.ndarray = np.zeros((len(pelvis), 156), dtype=np.float32)
    poses[:, :3] = (Rotation.from_euler("z", heading_rad[:, None]) * stand_up).as_rotvec()
    return PLCSMotionClip.from_amass_arrays(
        source_path=tmp_path / "walk_poses.npz",
        category="walking",
        gender="neutral",
        fps=120.0,
        poses=poses,
        trans=(pelvis - _RigidSmplh.pelvis_rest.numpy()).astype(np.float32),
        betas=np.zeros(16, dtype=np.float32),
    )


def test_accad_root_is_the_pelvis_while_the_body_turns(tmp_path: Path) -> None:
    pelvis = np.asarray([[0.0, 0.0, 0.95], [0.3, 0.1, 0.9], [0.5, 0.4, 1.0]])
    source = _capture(tmp_path, pelvis, np.radians([0.0, 90.0, 200.0]))

    clip = _rigid_adapter(tmp_path).convert(source)

    np.testing.assert_allclose(clip.root_translation_m, pelvis, atol=1e-6)
    hip_centre = clip.joints_3d_m[:, [11, 12]].mean(axis=1)
    np.testing.assert_allclose(
        hip_centre - clip.root_translation_m,
        np.tile([0.0, 0.0, -0.08], (3, 1)),
        atol=1e-6,
    )


def test_court_labels_do_not_depend_on_the_direction_of_the_capture(
    tmp_path: Path,
) -> None:
    """One motion, filmed after turning the studio, must get one set of labels."""
    pelvis = np.asarray([[0.0, 0.0, 0.95], [0.3, 0.1, 0.9], [0.5, 0.4, 1.0]])
    heading = np.radians([0.0, 20.0, 50.0])
    adapter = _rigid_adapter(tmp_path)

    placed = []
    for studio_rad in np.radians([0.0, 90.0, 200.0]):
        turn = Rotation.from_euler("z", studio_rad)
        source = _capture(tmp_path, turn.apply(pelvis), heading + studio_rad)
        placed.append(
            place_motion_on_court(
                adapter.convert(source),
                initial_x_m=2.0,
                initial_y_m=-3.0,
                initial_yaw_rad=0.4,
            )
        )

    for other in placed[1:]:
        np.testing.assert_allclose(other.position, placed[0].position, atol=1e-6)
        np.testing.assert_allclose(
            other.canonical_pose_3d, placed[0].canonical_pose_3d, atol=1e-5
        )
        np.testing.assert_allclose(
            other.world_joints_3d, placed[0].world_joints_3d, atol=1e-5
        )


def test_accad_adapter_uses_the_exact_coco17_vertex_regressor(tmp_path: Path) -> None:
    frames = 2
    source = PLCSMotionClip.from_amass_arrays(
        source_path=tmp_path / "walk_poses.npz",
        category="walking",
        gender="neutral",
        fps=120.0,
        poses=np.zeros((frames, 156), dtype=np.float32),
        trans=np.zeros((frames, 3), dtype=np.float32),
        betas=np.zeros(16, dtype=np.float32),
    )

    class FakeModel:
        num_betas = 16

        def __call__(self, **kwargs: object) -> SimpleNamespace:
            count = int(torch.as_tensor(kwargs["transl"]).shape[0])
            vertices = torch.zeros((count, 6890, 3), dtype=torch.float32)
            vertices[:, 0] = torch.tensor([1.0, 2.0, 3.0])
            return SimpleNamespace(vertices=vertices, joints=torch.zeros((count, 52, 3)))

    adapter = AccadCoco17Adapter(
        smplh_model_path=tmp_path / "SMPLH_NEUTRAL.pkl",
        coco17_regressor_path=tmp_path / "regressor.pt",
        device="cpu",
    )
    adapter._models["neutral"] = FakeModel()
    regressor = torch.zeros((17, 6890), dtype=torch.float32)
    regressor[:, 0] = 1.0
    adapter._regressor = regressor

    clip = adapter.convert(source)

    np.testing.assert_array_equal(
        clip.joints_3d_m,
        np.tile(np.asarray([1.0, 2.0, 3.0], dtype=np.float32), (frames, 17, 1)),
    )
    assert clip.fps == 120.0
    assert clip.frame_count == frames
