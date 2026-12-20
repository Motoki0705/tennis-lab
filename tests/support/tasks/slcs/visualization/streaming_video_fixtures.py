from pathlib import Path
from types import SimpleNamespace
from typing import cast

import numpy as np
from numpy.typing import NDArray

from src.tasks.slcs.data.dataset import ClipArrays
from src.tasks.slcs.visualization import overlay_2d
from src.tasks.slcs.visualization.renderer_3d import (
    SceneRenderInputs,
)


def _scene(n: int = 3) -> SceneRenderInputs:
    return SceneRenderInputs(
        player_position_m=np.zeros((1, n, 3), np.float32),
        player_yaw_rad=np.zeros((1, n), np.float32),
        ball_position_m=np.zeros((n, 3), np.float32),
        gt_player_position_m=None,
        gt_player_yaw_rad=None,
        gt_ball_position_m=None,
        gt_player_valid=None,
        gt_ball_valid=None,
    )


def _clip(path: Path, n: int = 3) -> ClipArrays:
    # Only the public rendering inputs are needed; no label/model fixtures.
    return cast(
        ClipArrays,
        SimpleNamespace(
            manifest=SimpleNamespace(
                camera_ids=("cam0",),
                media_path=lambda _: path,
                width=96,
                height=64,
                clip_id="clip",
            ),
            fps=12.0,
            num_frames=n,
            court_kp=np.zeros((1, n, 14, 2), np.float32),
            court_vis=np.zeros((1, n, 14), np.float32),
            human_kp_2d=np.zeros((1, 1, n, 17, 2), np.float32),
            human_kp_vis=np.zeros((1, 1, n, 17), np.float32),
            ball_uv=np.zeros((1, n, 2), np.float32),
            ball_vis=np.zeros((1, n), bool),
        ),
    )


def _overlay(clip: ClipArrays, output: Path, n: int | None = None) -> tuple[Path, int]:
    scene = _scene(clip.num_frames if n is None else n)
    result: tuple[Path, int] = overlay_2d.render_overlay_video(
        clip,
        0,
        player_position_m=scene.player_position_m,
        player_yaw_rad=scene.player_yaw_rad,
        ball_position_m=scene.ball_position_m,
        output_path=output,
        court_kp_indices=tuple(range(14)),
        min_homography_points=4,
        court_visibility_threshold=0.5,
    )
    return result


def _frames(n: int = 3) -> NDArray[np.uint8]:
    frames: NDArray[np.uint8] = np.zeros((n, 64, 96, 3), np.uint8)
    frames[..., 0] = np.arange(n)[:, None, None] * 35 + 60
    frames[..., 1] = 110
    return frames
