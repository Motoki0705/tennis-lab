from __future__ import annotations

import math

import torch

from src.tasks.plcs.geometry import (
    SyntheticBBoxConfig,
    compute_camera_features,
    compute_cliffcam_features,
    compute_synthetic_bbx_xys,
    normalize_kp2d_bbox,
    project_world_coco17_to_pixel,
)
from src.utils.projection.camera_projector import (
    MIXED_LAYOUT,
    CameraConfig,
    CameraProjector,
)
from src.utils.schema.court import STANDARD_COURT_CONFIG
from src.utils.schema.court_normalization import (
    normalize_court_position,
)


def _make_projector() -> CameraProjector:
    return CameraProjector(
        config=CameraConfig(
            z_min=3.2,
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


def _synthetic_monocular_inputs(
    *,
    batch_size: int = 2,
    seq_len: int = 16,
) -> dict[str, torch.Tensor]:
    projector = _make_projector()
    cams = projector.cameras()
    t = torch.linspace(0.0, 1.0, seq_len, dtype=torch.float32)

    base_offsets = torch.tensor(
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
            [0.14, 0.03, -0.86],
            [-0.14, 0.03, -0.86],
        ],
        dtype=torch.float32,
    )

    world_list = []
    R_list, C_list, fx_list, cx_list, cy_list, w_list, h_list = [], [], [], [], [], [], []
    for b in range(batch_size):
        cam = cams[b % len(cams)]
        root = torch.stack(
            [
                1.2 * torch.sin(2.0 * math.pi * t + 0.3 * b),
                -5.5 + 1.5 * t,
                torch.full_like(t, 0.90),
            ],
            dim=-1,
        )
        world_list.append(root[:, None, :] + base_offsets[None, :, :])
        R_list.append(cam.R)
        C_list.append(cam.C)
        fx_list.append(cam.f)
        cx_list.append(cam.cx)
        cy_list.append(cam.cy)
        w_list.append(float(cam.w))
        h_list.append(float(cam.h))

    world_kp = torch.stack(world_list, dim=0)  # (B, T, 17, 3)
    R = torch.stack(R_list, dim=0)
    C = torch.stack(C_list, dim=0)
    fx = torch.tensor(fx_list, dtype=torch.float32)
    cx = torch.tensor(cx_list, dtype=torch.float32)
    cy = torch.tensor(cy_list, dtype=torch.float32)
    w = torch.tensor(w_list, dtype=torch.float32)
    h = torch.tensor(h_list, dtype=torch.float32)

    uv_px, in_front = project_world_coco17_to_pixel(
        world_kp, R_w2c=R, C_w=C, fx=fx, fy=fx, cx0=cx, cy0=cy
    )
    vis = in_front.float()
    bbx_xys, frame_observed = compute_synthetic_bbx_xys(
        uv_px, vis, config=SyntheticBBoxConfig(min_visible_joints=2)
    )
    kp2d_norm, _ = normalize_kp2d_bbox(uv_px, vis, bbx_xys, frame_observed)
    cliffcam = compute_cliffcam_features(
        bbx_xys, frame_observed, fx=fx, fy=fx, cx0=cx, cy0=cy
    )
    cam_feat = compute_camera_features(
        R, C, fx=fx, fy=fx, cx0=cx, cy0=cy, image_w=w, image_h=h, seq_len=seq_len
    )
    padding_mask = torch.zeros((batch_size, seq_len), dtype=torch.bool)
    pelvis = 0.5 * (world_kp[:, :, 11] + world_kp[:, :, 12])
    position = normalize_court_position(pelvis)
    transverse = world_kp[:, :, 11, :2] - world_kp[:, :, 12, :2]
    rotation = torch.nn.functional.normalize(transverse, dim=-1)

    return {
        "kp2d_norm": kp2d_norm,
        "cliffcam": cliffcam,
        "cam_feat": cam_feat,
        "bbx_xys": bbx_xys,
        "frame_observed": frame_observed,
        "padding_mask": padding_mask,
        "camera_R_in": R,
        "camera_C_in": C,
        "camera_f_in": fx,
        "camera_cx_in": cx,
        "camera_cy_in": cy,
        "camera_w": w,
        "camera_h": h,
        "human_kp_3d": world_kp,
        "position": position,
        "rotation": rotation,
        "human_kp_px": uv_px,
        "human_vis": in_front,
    }
