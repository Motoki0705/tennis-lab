"""Unit & integration tests for tennis_scene monocular PLCS (+ HTD-Refine) component."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from numpy.typing import NDArray

from src.tasks.plcs.inference.htd_refiner import HTDRefinerConfig
from src.tennis_scene.pipeline.components.court.camera_alignment import (
    CameraAlignmentOutput,
)
from src.tennis_scene.pipeline.components.court.camera_geometry import (
    CalibrationSet,
)
from src.tennis_scene.pipeline.components.scene.monocular_plcs import (
    MonocularPLCSConfig,
    MonocularPLCSPlayerInput,
    MonocularPLCSReconstructionModule,
    build_single_view_geometry,
    reconstruct_players_monocular_plcs,
)
from src.tennis_scene.pipeline.observation_types import (
    group_observations,
)
from src.tennis_scene.pipeline.runtime.errors import ReconstructionUnavailable
from src.utils.geometry.triangulation import PinholeCamera
from tests.support.tennis_scene.pipeline.components.monocular_plcs_fixtures import (
    _build_pinhole_cameras,
    _build_tiny_predictor,
    _make_clip_source,
    _make_observations_for_cameras,
    _synthetic_player_world_kp,
)


class TestMonocularPLCSPipelineComponent:
    def test_rejects_uncalibrated_camera_explicitly_with_zero_fallback(
        self, tmp_path: Path
    ) -> None:
        empty_cal = CalibrationSet(views=(), excluded={"cam0": "no_accepted_homography"})
        with pytest.raises(ReconstructionUnavailable, match="no accepted court calibration"):
            build_single_view_geometry(empty_cal, "cam0")

        cams = _build_pinhole_cameras(count=1)
        world_kp = _synthetic_player_world_kp(seq_len=8, fps=30.0)
        obs = _make_observations_for_cameras(cams, world_kp, [np.ones(8, dtype=np.bool_)])
        grouped = group_observations(obs, np.zeros((1, 8, 1), dtype=np.int64), threshold=0.15)
        source = _make_clip_source(tmp_path, ("cam0",), 8)
        module = MonocularPLCSReconstructionModule(
            ("cam0",),
            MonocularPLCSConfig(htd_refine=False),
            predictor=_build_tiny_predictor(),
        )
        assert module.model_specs() == {}
        with pytest.raises(ReconstructionUnavailable, match="calibrated aligned cameras"):
            module.process(
                MonocularPLCSPlayerInput(
                    source=source,
                    alignment=CameraAlignmentOutput(geometry=None),
                    raw=obs,
                    grouped=grouped,
                )
            )

    def test_rejects_non_canonical_intrinsic_matrices(self) -> None:
        """Finding #4: K with skew, K[2,2]!=1, or non-zero bottom-row off-diagonals must fail loudly."""
        base_cam = _build_pinhole_cameras(count=1)[0]
        world_kp = _synthetic_player_world_kp(seq_len=6, fps=30.0)
        obs = _make_observations_for_cameras(
            [base_cam], world_kp, [np.ones(6, dtype=np.bool_)]
        )
        grouped = group_observations(
            obs, np.zeros((1, 6, 1), dtype=np.int64), threshold=0.15
        )
        predictor = _build_tiny_predictor()
        cfg = MonocularPLCSConfig(htd_refine=False)

        bad_matrices = [
            np.array([[900.0, 12.0, 640.0], [0.0, 900.0, 360.0], [0.0, 0.0, 1.0]]),  # skew
            np.array([[900.0, 0.0, 640.0], [5.0, 900.0, 360.0], [0.0, 0.0, 1.0]]),   # K[1,0]!=0
            np.array([[900.0, 0.0, 640.0], [0.0, 900.0, 360.0], [0.0, 0.0, 2.0]]),   # K[2,2]!=1
            np.array([[900.0, 0.0, 640.0], [0.0, 900.0, 360.0], [0.01, 0.0, 1.0]]),  # K[2,0]!=0
        ]
        for bad_k in bad_matrices:
            bad_cam = PinholeCamera("cam0", bad_k, base_cam.rotation, base_cam.translation)
            with pytest.raises(ValueError, match="canonical zero-skew"):
                reconstruct_players_monocular_plcs(
                    grouped,
                    obs,
                    [bad_cam],
                    predictor=predictor,
                    fps=30.0,
                    config=cfg,
                )

    def test_view_switch_masks_unsupported_velocity_and_acceleration_in_stage_b(self) -> None:
        """Finding #3: view switch t=4->5 must not inject cam0 endpoint vel/acc or zero-vel bias."""
        from src.tasks.plcs.model_io.contracts import PLCSPhysicalPrediction

        cams = _build_pinhole_cameras(count=2)
        seq_len = 10
        fps = 30.0
        world_kp = _synthetic_player_world_kp(seq_len=seq_len, fps=fps).numpy()
        # cam0 observes frames 0..4, cam1 observes frames 5..9 (clean switch at 4->5!).
        obs0: NDArray[np.bool_] = np.zeros((seq_len,), dtype=np.bool_)
        obs0[:5] = True
        obs1: NDArray[np.bool_] = np.zeros((seq_len,), dtype=np.bool_)
        obs1[5:] = True

        raw_obs = _make_observations_for_cameras(
            cams, torch.from_numpy(world_kp), [obs0, obs1]
        )
        obj_ids = np.where(raw_obs.observed, 0, -1).astype(np.int64)
        grouped = group_observations(raw_obs, obj_ids, threshold=0.15)

        gt_vel = np.zeros_like(world_kp)
        gt_vel[:-1] = (world_kp[1:] - world_kp[:-1]) * fps
        gt_acc = np.zeros_like(world_kp)
        gt_acc[1:-1] = (world_kp[2:] - 2.0 * world_kp[1:-1] + world_kp[:-2]) * (fps**2)

        def _make_predictor(endpoint_spike: float) -> object:
            class _SwitchPredictor:
                def predict_monocular_sequence(self, **kwargs: object) -> PLCSPhysicalPrediction:
                    obs_in = np.asarray(kwargs["frame_observed"], dtype=np.bool_)
                    kp_out = np.where(obs_in[:, None, None], world_kp, np.nan)
                    vel_out = gt_vel.copy()
                    acc_out = gt_acc.copy()
                    C_w = np.asarray(kwargs["C_w"], dtype=np.float64)
                    if np.allclose(C_w, cams[0].center, atol=1e-3):
                        # Unsupervised endpoint of cam0 (t=4) for vel & acc!
                        vel_out[4] = endpoint_spike
                        acc_out[4] = endpoint_spike
                    else:
                        # Unsupervised startpoint of cam1 (t=5) for acc!
                        acc_out[5] = endpoint_spike
                    return PLCSPhysicalPrediction(
                        position_meters=kp_out[None, :, 11, :].astype(np.float32),
                        yaw_radians=np.zeros((1, seq_len), dtype=np.float32),
                        world_kp_3d_meters=kp_out[None].astype(np.float32),
                        pred_vel_3d_mps=vel_out[None].astype(np.float32),
                        pred_acc_3d_mps2=acc_out[None].astype(np.float32),
                        valid_frame_mask=obs_in[None],
                    )

            return _SwitchPredictor()

        cfg = MonocularPLCSConfig(
            htd_refine=True,
            htd_config=HTDRefinerConfig(
                num_steps=15,
                vel_weight=10.0,
                acc_weight=5.0,
                reproj_weight=0.0,
                bone_var_weight=0.0,
                bone_sym_weight=0.0,
                contact_weight=0.0,
                ground_penetration_weight=0.0,
                jerk_weight=0.0,
                init_anchor_weight=0.01,
            ),
        )
        res_clean = reconstruct_players_monocular_plcs(
            grouped, raw_obs, cams, predictor=_make_predictor(0.0), fps=fps, config=cfg  # type: ignore[arg-type]
        )
        res_spiked = reconstruct_players_monocular_plcs(
            grouped, raw_obs, cams, predictor=_make_predictor(1e6), fps=fps, config=cfg  # type: ignore[arg-type]
        )
        # Unsupervised endpoint spikes across the view switch must have ZERO effect!
        np.testing.assert_allclose(
            res_clean.skeleton.positions, res_spiked.skeleton.positions, atol=1e-5, rtol=1e-5
        )
        # And the view-switch step (t=4->5) must NOT be pulled toward zero velocity!
        np.testing.assert_allclose(
            res_clean.skeleton.positions[0], world_kp, atol=1e-3, rtol=1e-3
        )
