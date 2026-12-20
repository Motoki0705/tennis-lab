from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray

from src.tasks.base.generate_dataset import resolve_court_keypoint_contract
from src.tasks.plcs.geometry.monocular_camera_bbox import (
    SyntheticBBoxConfig,
    compute_synthetic_bbx_xys,
    project_world_coco17_to_pixel,
)
from src.tasks.plcs.inference.predictor import PLCSPredictor
from src.tasks.plcs.model_io.adapters import PLCSModelIOAdapter
from src.tasks.plcs.model_io.contracts import PLCSInputProfile
from src.tasks.plcs.models.plcs_monocular_gvhmr_model import PLCSMonocularGVHMRModel
from src.tennis_scene.pipeline.components.court.court_kp import CourtKPResult
from src.tennis_scene.pipeline.contracts import ClipSource, SourceVideo
from src.tennis_scene.pipeline.observation_types import (
    ObjectObservations,
)
from src.utils.geometry.keypoints import normalize_grid_keypoints
from src.utils.geometry.triangulation import PinholeCamera
from src.utils.projection.camera_projector import (
    MIXED_LAYOUT,
    CameraConfig,
    CameraProjector,
)
from src.utils.schema.court import (
    STANDARD_COURT_CONFIG,
    CourtConfig,
    court_keypoints_3d,
)


def _build_pinhole_cameras(count: int = 2) -> list[PinholeCamera]:
    proj = CameraProjector(
        config=CameraConfig(
            z_min=3.5,
            z_max=5.0,
            hfov_deg=60.0,
            image_size=(1280, 720),
            fixed_look_at=(0.0, 0.0, 0.0),
            fixed_baseline_clear_extra=0.0,
            fixed_position_noise_radius=0.0,
            fixed_look_at_xy_radius=0.0,
            layout=MIXED_LAYOUT,
            broadcast_setback=22.0,
            broadcast_height=8.0,
            broadcast_hfov_deg=35.0,
            broadcast_look_at_y=0.0,
            broadcast_look_at_height=0.5,
            broadcast_position_noise_radius=0.0,
            broadcast_look_at_xy_radius=0.0,
            broadcast_hfov_jitter_deg=0.0,
            broadcast_setback_range=(20.0, 26.0),
            broadcast_height_range=(7.0, 10.0),
            broadcast_court_width_frac_range=(0.55, 0.75),
        ),
        court_config=STANDARD_COURT_CONFIG,
    )
    cams: list[PinholeCamera] = []
    for idx, cam in enumerate(proj.cameras()[:count]):
        K = np.array(
            [
                [float(cam.f), 0.0, float(cam.cx)],
                [0.0, float(cam.f), float(cam.cy)],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        R = cam.R.numpy().astype(np.float64)
        C = cam.C.numpy().astype(np.float64)
        t = -(R @ C)
        cams.append(PinholeCamera(f"cam{idx}", K, R, t))
    return cams


def _synthetic_player_world_kp(seq_len: int = 16, fps: float = 30.0) -> torch.Tensor:
    t = torch.arange(seq_len, dtype=torch.float32) / fps
    root = torch.stack(
        [
            0.6 * torch.sin(2.0 * math.pi * 0.5 * t),
            -4.5 + 0.5 * t,
            torch.full_like(t, 0.92),
        ],
        dim=-1,
    )
    offsets = torch.tensor(
        [
            [0.00, -0.08, 0.66],
            [0.03, -0.10, 0.69],
            [-0.03, -0.10, 0.69],
            [0.07, -0.06, 0.67],
            [-0.07, -0.06, 0.67],
            [0.19, 0.00, 0.48],
            [-0.19, 0.00, 0.48],
            [0.28, -0.08, 0.24],
            [-0.28, -0.08, 0.24],
            [0.33, -0.20, 0.06],
            [-0.33, -0.20, 0.06],
            [0.12, 0.00, 0.00],
            [-0.12, 0.00, 0.00],
            [0.14, -0.06, -0.43],
            [-0.14, -0.06, -0.43],
            [0.14, 0.03, -0.88],
            [-0.14, 0.03, -0.88],
        ],
        dtype=torch.float32,
    )
    return root[:, None, :] + offsets[None, :, :]


def _build_tiny_predictor() -> PLCSPredictor:
    torch.manual_seed(13)
    model = PLCSMonocularGVHMRModel(
        hidden_dim=32,
        num_layers=2,
        num_heads=4,
        mlp_ratio=2.0,
        dropout=0.0,
        max_seq_len=64,
        sliding_window_len=16,
        enable_pva_heads=True,
        predict_static_contact=True,
    )
    model.eval()
    adapter = PLCSModelIOAdapter(
        model_type=PLCSMonocularGVHMRModel,
        profile=PLCSInputProfile.MONOCULAR,
        num_court_tokens=14,
        camera_index=0,
        output_rank=3,
        predict_canonical_pose=True,
        predict_auxiliary_position=False,
        predict_world_pose=True,
        enable_pva_heads=True,
        predict_static_contact=True,
        max_sequence_length=64,
        court_keypoint_contract=resolve_court_keypoint_contract("physical_v1"),
    )
    return PLCSPredictor(model=model, adapter=adapter, device=torch.device("cpu"))


def _make_clip_source(tmp_path: Path, camera_ids: tuple[str, ...], num_frames: int) -> ClipSource:
    videos = tuple(
        SourceVideo(
            camera_id=cid,
            path=tmp_path / f"{cid}.mp4",
            sha256="0" * 64,
            num_frames=num_frames,
            fps=30.0,
            width=1280,
            height=720,
        )
        for cid in camera_ids
    )
    return ClipSource(clip_id="clip_mono_test", videos=videos)


def _make_court_kp(cameras: list[PinholeCamera], num_frames: int) -> CourtKPResult:
    court_xyz = court_keypoints_3d(CourtConfig(0.914, None)).numpy()[:14]
    kp_list = []
    vis_list = []
    for cam in cameras:
        uv_px, front = cam.project(court_xyz)
        kp_grid = normalize_grid_keypoints(uv_px.astype(np.float32), 1280, 720)
        kp_list.append(np.repeat(kp_grid[None, ...], num_frames, axis=0))
        vis_list.append(np.repeat(front.astype(np.float32)[None, ...], num_frames, axis=0))
    return CourtKPResult(
        keypoints=np.stack(kp_list, axis=0),
        visibility=np.stack(vis_list, axis=0),
        frame_indices=np.arange(num_frames, dtype=np.int32),
        diagnostics={"output_keypoint_contract": "camera_view_v2"},
    )


def _make_observations_for_cameras(
    cameras: list[PinholeCamera],
    world_kp: torch.Tensor,
    observed_masks: list[np.ndarray],
    *,
    inject_gsi_boxes_on_unobserved: bool = False,
) -> ObjectObservations:
    views = len(cameras)
    frames = world_kp.shape[0]
    uv = np.zeros((views, frames, 1, 17, 2), dtype=np.float32)
    conf = np.zeros((views, frames, 1, 17), dtype=np.float32)
    obs = np.zeros((views, frames, 1), dtype=np.bool_)
    boxes: NDArray[np.float32] = np.zeros((views, frames, 1, 3), dtype=np.float32)
    ids: NDArray[np.int64] = np.zeros((views, 1), dtype=np.int64)

    for v, cam in enumerate(cameras):
        uv_t, in_front = project_world_coco17_to_pixel(
            world_kp.unsqueeze(0),
            R_w2c=torch.from_numpy(cam.rotation.astype(np.float32)).unsqueeze(0),
            C_w=torch.from_numpy(cam.center.astype(np.float32)).unsqueeze(0),
            fx=torch.tensor([float(cam.intrinsic[0, 0])]),
            fy=torch.tensor([float(cam.intrinsic[1, 1])]),
            cx0=torch.tensor([float(cam.intrinsic[0, 2])]),
            cy0=torch.tensor([float(cam.intrinsic[1, 2])]),
        )
        vis_all = in_front[0]
        bbx, _ = compute_synthetic_bbx_xys(
            uv_t[0],
            vis_all,
            config=SyntheticBBoxConfig(),
        )
        m = observed_masks[v]
        obs[v, :, 0] = m
        uv[v, :, 0] = uv_t[0].numpy()
        conf[v, :, 0] = np.where(m[:, None], 0.9, 0.0).astype(np.float32)
        if inject_gsi_boxes_on_unobserved:
            # Simulate GSI-interpolated non-zero boxes and 2D keypoints on unobserved frames!
            boxes[v, :, 0] = bbx.numpy()
            conf[v, ~m, 0, :] = 0.85
        else:
            boxes[v, m, 0] = bbx.numpy()[m]

    return ObjectObservations(
        camera_ids=tuple(c.camera_id for c in cameras),
        size=(1280, 720),
        fps=30.0,
        uv_px=uv,
        confidence=conf,
        observed=obs,
        local_track_ids=ids,
        boxes_xys=boxes,
    )
