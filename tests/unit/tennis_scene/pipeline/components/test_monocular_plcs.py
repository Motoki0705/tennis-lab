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
    CameraGeometryConfig,
    LocalCourtCalibration,
    SideEvidence,
    resolve_camera_geometry,
)
from src.tennis_scene.pipeline.components.court.court_calibration import (
    CourtCalibrationOutput,
)
from src.tennis_scene.pipeline.components.scene.monocular_plcs import (
    MonocularPLCSConfig,
    MonocularPLCSPlayerInput,
    MonocularPLCSReconstructionModule,
    SkeletonOnlyPlacementInput,
    SkeletonOnlyPlacementModule,
    build_single_view_geometry,
    reconstruct_players_monocular_plcs,
)
from src.tennis_scene.pipeline.components.scene.scene_assembly import (
    SceneAssemblyInput,
    SceneAssemblyModule,
)
from src.tennis_scene.pipeline.observation_types import (
    ObjectObservations,
    group_observations,
)
from src.tennis_scene.pipeline.runtime.errors import ReconstructionUnavailable
from src.tennis_scene.schema import validate_scene_result_arrays
from src.utils.geometry.triangulation import PinholeCamera, PointRejection
from tests.support.tennis_scene.pipeline.components.monocular_plcs_fixtures import (
    _build_pinhole_cameras,
    _build_tiny_predictor,
    _make_clip_source,
    _make_court_kp,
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

    def test_multiview_component_and_skeleton_only_placement_assemble_scene_v2(
        self, tmp_path: Path
    ) -> None:
        cams = _build_pinhole_cameras(count=2)
        seq_len = 14
        world_kp = _synthetic_player_world_kp(seq_len=seq_len, fps=30.0)
        # View 0 misses frames 10..13 while view 1 still observes frames 10..13 (single-view occlusion recovery!).
        obs0: NDArray[np.bool_] = np.ones((seq_len,), dtype=np.bool_)
        obs0[10:14] = False
        obs1: NDArray[np.bool_] = np.ones((seq_len,), dtype=np.bool_)
        obs1[4:6] = False
        # Both views miss frame 7 -> must stay strictly invalid!
        obs0[7] = False
        obs1[7] = False

        raw_obs = _make_observations_for_cameras(
            cams, world_kp, [obs0, obs1], inject_gsi_boxes_on_unobserved=True
        )
        obj_ids = np.where(raw_obs.observed, 0, -1).astype(np.int64)
        grouped = group_observations(raw_obs, obj_ids, threshold=0.15)
        source = _make_clip_source(tmp_path, ("cam0", "cam1"), seq_len)
        court = _make_court_kp(cams, seq_len)

        cal_set = CalibrationSet(
            views=tuple(
                LocalCourtCalibration(c, idx, 0, np.eye(3, dtype=np.float64), 1.5)
                for idx, c in enumerate(cams)
            ),
            excluded={},
        )
        geom = resolve_camera_geometry(
            cal_set,
            "cam0",
            (False, False),
            (
                SideEvidence(
                    "plcs",
                    grouped.uv_px[:, :, :, [5, 6, 11, 12]],
                    grouped.visibility[:, :, :, [5, 6, 11, 12]],
                    40.0,
                ),
            ),
            config=CameraGeometryConfig(side_min_frames=2),
        )
        alignment = CameraAlignmentOutput(geometry=geom)
        cal_out = CourtCalibrationOutput(
            court=court,
            calibration=cal_set,
            reference_camera="cam0",
            footpoint_polygons={"cam0": None, "cam1": None},
        )

        mono_module = MonocularPLCSReconstructionModule(
            ("cam0", "cam1"),
            MonocularPLCSConfig(
                htd_refine=True,
                htd_config=HTDRefinerConfig(num_steps=10),
                use_multiview_reprojection_refine=True,
            ),
            predictor=_build_tiny_predictor(),
        )
        tri_out = mono_module.process(
            MonocularPLCSPlayerInput(
                source=source,
                alignment=alignment,
                raw=raw_obs,
                grouped=grouped,
            )
        )
        assert tri_out.skeleton is not None
        # Frame 7 (unobserved in all views) MUST be invalid with INSUFFICIENT_VIEWS!
        assert not tri_out.skeleton.valid[0, 7].any()
        assert (tri_out.skeleton.reasons[0, 7] == int(PointRejection.INSUFFICIENT_VIEWS)).all()
        # Frames 10..13 (observed ONLY in cam1, where DLT cannot triangulate!) ARE reconstructed!
        assert tri_out.skeleton.valid[0, 10:14].all()

        placement_module = SkeletonOnlyPlacementModule()
        placement_out = placement_module.process(SkeletonOnlyPlacementInput(skeleton=tri_out))
        assert placement_out.players is not None
        assert not placement_out.players.smpl_valid.any()
        assert placement_out.players.diagnostics["hmr2_used"] is False
        assert placement_out.players.diagnostics["smplx_used"] is False

        assembly = SceneAssemblyModule(
            ("cam0", "cam1"),
            require_people=True,
            require_ball=False,
            require_body=False,
            include_ball=False,
        )
        scene = assembly.process(
            SceneAssemblyInput(
                source=source,
                calibration=cal_out,
                alignment=alignment,
                people=grouped,
                skeleton=tri_out,
                ball=None,
                placement=placement_out,
            )
        )
        validate_scene_result_arrays(scene)
        assert scene.metadata["status"] == "ok"
        assert scene.player_valid is not None
        assert scene.player_valid[0, 10:14].all()
        assert not scene.player_valid[0, 7]
        assert scene.player_smpl_valid is not None and not scene.player_smpl_valid.any()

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

    def test_invalid_view_prediction_is_excluded_from_stage_b_and_inliers(self) -> None:
        """Finding #2: invalid view prediction at t=3 must not affect Stage B or inliers."""
        from dataclasses import replace

        cams = _build_pinhole_cameras(count=2)
        seq_len = 8
        world_kp = _synthetic_player_world_kp(seq_len=seq_len, fps=30.0)
        base_pred = _build_tiny_predictor()

        class _InvalidFrameOnCam0Predictor:
            """Marks cam0 frame t=3 invalid (NaN + valid_frame_mask=False)."""

            def predict_monocular_sequence(self, **kwargs: object) -> object:
                res = base_pred.predict_monocular_sequence(**kwargs)  # type: ignore[arg-type]
                C_w = np.asarray(kwargs["C_w"], dtype=np.float64)
                if np.allclose(C_w, cams[0].center, atol=1e-3):
                    assert res.world_kp_3d_meters is not None
                    assert res.valid_frame_mask is not None
                    kp_mod = res.world_kp_3d_meters.copy()
                    mask_mod = res.valid_frame_mask.copy()
                    kp_mod[0, 3] = np.nan
                    mask_mod[0, 3] = False
                    return replace(
                        res,
                        world_kp_3d_meters=kp_mod,
                        valid_frame_mask=mask_mod,
                    )
                return res

        obs_clean = _make_observations_for_cameras(
            cams, world_kp, [np.ones(seq_len, dtype=np.bool_), np.ones(seq_len, dtype=np.bool_)]
        )
        uv_perturbed = obs_clean.uv_px.copy()
        uv_perturbed[0, 3, 0] += 300.0  # Huge 2D perturbation on cam0 frame 3!
        obs_perturbed = ObjectObservations(
            camera_ids=obs_clean.camera_ids,
            size=obs_clean.size,
            fps=obs_clean.fps,
            uv_px=uv_perturbed,
            confidence=obs_clean.confidence,
            observed=obs_clean.observed,
            local_track_ids=obs_clean.local_track_ids,
            boxes_xys=obs_clean.boxes_xys,
        )
        obj_ids: NDArray[np.int64] = np.zeros((2, seq_len, 1), dtype=np.int64)
        grp_clean = group_observations(obs_clean, obj_ids, threshold=0.15)
        grp_pert = group_observations(obs_perturbed, obj_ids, threshold=0.15)
        cfg = MonocularPLCSConfig(
            htd_refine=True,
            htd_config=HTDRefinerConfig(num_steps=12, reproj_weight=8.0),
            use_multiview_reprojection_refine=True,
        )
        wrapper = _InvalidFrameOnCam0Predictor()

        res_a = reconstruct_players_monocular_plcs(
            grp_clean, obs_clean, cams, predictor=wrapper, fps=30.0, config=cfg  # type: ignore[arg-type]
        )
        res_b = reconstruct_players_monocular_plcs(
            grp_pert, obs_perturbed, cams, predictor=wrapper, fps=30.0, config=cfg  # type: ignore[arg-type]
        )
        np.testing.assert_allclose(
            res_a.skeleton.positions, res_b.skeleton.positions, atol=1e-5, rtol=1e-5
        )
        # cam0 (view 0) at frame 3 must NOT be an inlier and must have 0 reprojection diagnostic!
        assert not res_a.skeleton.inliers[0, 0, 3].any()
        assert not res_b.skeleton.inliers[0, 0, 3].any()
        assert np.all(res_a.skeleton.reprojection_px[0, 0, 3] == 0.0)
        assert np.array_equal(res_a.skeleton.inliers, res_b.skeleton.inliers)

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
