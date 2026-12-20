"""Unit tests for PLCSMonocularGVHMRModel, monocular I/O adapter, PVA losses, and metrics."""

from __future__ import annotations

import math

import torch

from src.tasks.plcs.geometry import (
    CAMERA_FEATURE_DIM,
    compute_camera_features,
    project_world_coco17_to_pixel,
    so3_exp_map,
)
from src.tasks.plcs.models.plcs_monocular_gvhmr_model import PLCSMonocularGVHMRModel
from src.tasks.plcs.training.losses import PLCSLoss, PLCSLossConfig
from src.tasks.plcs.training.metrics import PLCSMetrics
from src.utils.geometry.court_pose import canonical_pose_to_world_pose
from src.utils.geometry.skeleton import (
    compute_bone_lengths,
    compute_joint_angles,
    compute_torsion_angles,
    compute_torso_twist,
)
from tests.support.tasks.plcs.models.plcs_monocular_gvhmr_model_fixtures import (
    _synthetic_monocular_inputs,
)


class TestPLCSMonocularGVHMRModel:
    def test_gvhmr_architecture_no_hmr2_and_non_degenerate_skeleton_output(self) -> None:
        model = PLCSMonocularGVHMRModel(
            hidden_dim=512,
            num_layers=12,
            num_heads=8,
            mlp_ratio=4.0,
            dropout=0.1,
            max_seq_len=512,
            sliding_window_len=120,
            enable_pva_heads=True,
            predict_static_contact=True,
        )
        model.eval()

        # Verify exact GVHMR hyperparameters and complete absence of HMR2 / imgseq parameters.
        assert len(model.blocks) == 12
        assert model.hidden_dim == 512
        assert not hasattr(model, "imgseq_embedder")
        assert all("imgseq" not in name and "hmr2" not in name for name, _ in model.named_parameters())

        inputs = _synthetic_monocular_inputs(batch_size=2, seq_len=12)
        # Include an unobserved gap at frames 5..6 on sample 0 to test occlusion handling!
        inputs["frame_observed"][0, 5:7] = False
        inputs["bbx_xys"][0, 5:7] = 0.0
        inputs["cliffcam"][0, 5:7] = 0.0
        inputs["kp2d_norm"][0, 5:7] = 0.0

        out = model(
            kp2d_norm=inputs["kp2d_norm"],
            cliffcam=inputs["cliffcam"],
            cam_feat=inputs["cam_feat"],
            bbx_xys=inputs["bbx_xys"],
            frame_observed=inputs["frame_observed"],
            padding_mask=inputs["padding_mask"],
            camera_R_in=inputs["camera_R_in"],
            camera_C_in=inputs["camera_C_in"],
            camera_f_in=inputs["camera_f_in"],
            camera_cx_in=inputs["camera_cx_in"],
            camera_cy_in=inputs["camera_cy_in"],
        )
        assert out["world_kp_3d"].shape == (2, 12, 17, 3)
        assert out["position"].shape == (2, 12, 3)
        assert out["rotation"].shape == (2, 12, 2)
        assert out["canonical_pose"].shape == (2, 12, 17, 3)
        assert out["pred_cam"].shape == (2, 12, 3)
        assert out["pred_vel_3d"].shape == (2, 12, 17, 3)
        assert out["pred_acc_3d"].shape == (2, 12, 17, 3)
        assert out["static_contact_logits"].shape == (2, 12, 4)

        # Canonical pose composed with position + rotation recovers world_kp_3d exactly!
        recomposed = canonical_pose_to_world_pose(
            out["canonical_pose"], out["position"], out["rotation"]
        )
        torch.testing.assert_close(recomposed, out["world_kp_3d"], atol=1e-5, rtol=1e-5)

        # Every non-padded skeleton frame MUST pass all 4 SkeletonValues.require_valid checks!
        for check_fn in (
            compute_bone_lengths,
            compute_joint_angles,
            compute_torsion_angles,
            compute_torso_twist,
        ):
            check_fn(out["world_kp_3d"]).require_valid("world_kp_3d")
            check_fn(out["canonical_pose"]).require_valid("canonical_pose")

    def test_strict_padding_invariance_even_beyond_sliding_window_with_gradients(self) -> None:
        """Valid frames must be invariant to trailing padding even when T_padded >> sliding_window_len."""
        torch.manual_seed(0)
        model = PLCSMonocularGVHMRModel(
            hidden_dim=128,
            num_layers=4,
            num_heads=4,
            mlp_ratio=4.0,
            dropout=0.0,
            max_seq_len=256,
            sliding_window_len=8,
            enable_pva_heads=True,
            predict_static_contact=True,
        )
        # Perturb zero-init gates so attention, MLP, and Conv1d PVA paths are actively exercised!
        with torch.no_grad():
            for block in model.blocks:
                block.gate_msa.fill_(0.5)
                block.gate_mlp.fill_(0.5)
        model.eval()

        valid_len = 10
        pad_extra = 24  # > 3x sliding_window_len so trailing padded queries have all-padded windows!
        unpadded = _synthetic_monocular_inputs(batch_size=2, seq_len=valid_len)

        padded = {
            "kp2d_norm": torch.cat(
                [unpadded["kp2d_norm"], torch.zeros((2, pad_extra, 17, 3))], dim=1
            ),
            "cliffcam": torch.cat(
                [unpadded["cliffcam"], torch.zeros((2, pad_extra, 3))], dim=1
            ),
            "cam_feat": torch.cat(
                [unpadded["cam_feat"], torch.zeros((2, pad_extra, CAMERA_FEATURE_DIM))],
                dim=1,
            ),
            "bbx_xys": torch.cat(
                [unpadded["bbx_xys"], torch.zeros((2, pad_extra, 3))], dim=1
            ),
            "frame_observed": torch.cat(
                [
                    unpadded["frame_observed"],
                    torch.zeros((2, pad_extra), dtype=torch.bool),
                ],
                dim=1,
            ),
            "padding_mask": torch.cat(
                [
                    unpadded["padding_mask"],
                    torch.ones((2, pad_extra), dtype=torch.bool),
                ],
                dim=1,
            ),
            "camera_R_in": unpadded["camera_R_in"],
            "camera_C_in": unpadded["camera_C_in"],
            "camera_f_in": unpadded["camera_f_in"],
            "camera_cx_in": unpadded["camera_cx_in"],
            "camera_cy_in": unpadded["camera_cy_in"],
        }

        out_unpadded = model(
            kp2d_norm=unpadded["kp2d_norm"],
            cliffcam=unpadded["cliffcam"],
            cam_feat=unpadded["cam_feat"],
            bbx_xys=unpadded["bbx_xys"],
            frame_observed=unpadded["frame_observed"],
            padding_mask=unpadded["padding_mask"],
            camera_R_in=unpadded["camera_R_in"],
            camera_C_in=unpadded["camera_C_in"],
            camera_f_in=unpadded["camera_f_in"],
            camera_cx_in=unpadded["camera_cx_in"],
            camera_cy_in=unpadded["camera_cy_in"],
        )
        out_padded = model(**padded)

        # Ensure no NaNs anywhere (including padded positions) AND backward pass has finite gradients!
        for key, tensor in out_padded.items():
            assert torch.isfinite(tensor).all(), f"{key} contains NaN/Inf on padded batch"
            torch.testing.assert_close(
                tensor[:, :valid_len],
                out_unpadded[key],
                atol=1e-5,
                rtol=1e-5,
            )

        loss = out_padded["world_kp_3d"][:, :valid_len].sum() + out_padded["pred_vel_3d"][:, :valid_len].sum()
        loss.backward()
        for name, param in model.named_parameters():
            if param.grad is not None:
                assert torch.isfinite(param.grad).all(), f"NaN gradient in {name}"

    def test_camera_rigid_transform_consistency(self) -> None:
        """Under a rigid world coordinate transform (R_delta, t_delta) with zero-init cam_feat gate,
        predicted world_kp_3d transforms by the exact same rigid transform."""
        model = PLCSMonocularGVHMRModel(
            hidden_dim=128,
            num_layers=2,
            num_heads=4,
            mlp_ratio=4.0,
            dropout=0.0,
            max_seq_len=128,
            sliding_window_len=60,
            enable_pva_heads=False,
            predict_static_contact=False,
        )
        model.eval()
        inputs = _synthetic_monocular_inputs(batch_size=2, seq_len=2)  # also tests B == T == 2!

        out_orig = model(
            kp2d_norm=inputs["kp2d_norm"],
            cliffcam=inputs["cliffcam"],
            cam_feat=inputs["cam_feat"],
            bbx_xys=inputs["bbx_xys"],
            frame_observed=inputs["frame_observed"],
            padding_mask=inputs["padding_mask"],
            camera_R_in=inputs["camera_R_in"],
            camera_C_in=inputs["camera_C_in"],
            camera_f_in=inputs["camera_f_in"],
            camera_cx_in=inputs["camera_cx_in"],
            camera_cy_in=inputs["camera_cy_in"],
        )

        R_delta = so3_exp_map(torch.tensor([0.0, 0.0, 0.6], dtype=torch.float32))
        t_delta = torch.tensor([1.5, -2.0, 0.4], dtype=torch.float32)

        R_new = inputs["camera_R_in"] @ R_delta.T
        C_new = (inputs["camera_C_in"] @ R_delta.T) + t_delta
        cam_feat_new = compute_camera_features(
            R_new,
            C_new,
            fx=inputs["camera_f_in"],
            fy=inputs["camera_f_in"],
            cx0=inputs["camera_cx_in"],
            cy0=inputs["camera_cy_in"],
            image_w=inputs["camera_w"],
            image_h=inputs["camera_h"],
            seq_len=2,
        )

        out_transformed = model(
            kp2d_norm=inputs["kp2d_norm"],
            cliffcam=inputs["cliffcam"],
            cam_feat=cam_feat_new,
            bbx_xys=inputs["bbx_xys"],
            frame_observed=inputs["frame_observed"],
            padding_mask=inputs["padding_mask"],
            camera_R_in=R_new,
            camera_C_in=C_new,
            camera_f_in=inputs["camera_f_in"],
            camera_cx_in=inputs["camera_cx_in"],
            camera_cy_in=inputs["camera_cy_in"],
        )
        expected_world = (out_orig["world_kp_3d"] @ R_delta.T) + t_delta
        torch.testing.assert_close(
            out_transformed["world_kp_3d"], expected_world, atol=1e-5, rtol=1e-5
        )


class TestMonocularAdapterLossesMetricsAndCheckpoint:
    def test_pva_losses_and_metrics_do_not_cross_padding_or_missing_boundaries(self) -> None:
        base_loss_dict: dict[str, object] = {
            "position_weight": 1.0,
            "position_smooth_l1_beta": 1.0,
            "rotation_weight": 1.0,
            "angle_weight": 0.5,
            "position_smoothness_weight": 0.0,
            "canonical_pose_weight": 1.0,
            "canonical_pose_smooth_l1_beta": 0.1,
            "reprojection_weight": 0.0,
            "reprojection_smooth_l1_beta": 0.01,
            "joint_angle_weight": 0.0,
            "torsion_angle_weight": 0.0,
            "torso_twist_weight": 0.0,
            "bone_length_weight": 0.1,
            "joint_angle_velocity_weight": 0.0,
            "torsion_angle_velocity_weight": 0.0,
            "torso_twist_velocity_weight": 0.0,
            "joint_angle_velocity_angle_weights": None,
            "torsion_angle_velocity_angle_weights": None,
            "world_kp_3d_weight": 2.0,
            "pva_velocity_weight": 1.0,
            "pva_acceleration_weight": 0.5,
            "kinematic_velocity_consistency_weight": 0.5,
            "kinematic_acceleration_consistency_weight": 0.25,
            "static_contact_weight": 0.5,
        }
        loss_fn = PLCSLoss(PLCSLossConfig.from_dict(base_loss_dict))
        inputs = _synthetic_monocular_inputs(batch_size=2, seq_len=10)

        # Make frames 7..9 padded on sample 0, and inject huge garbage on padded frames 7..9!
        pad_mask = torch.zeros((2, 10), dtype=torch.bool)
        pad_mask[0, 7:] = True
        target_kp = inputs["human_kp_3d"].clone()
        pred_kp_clean = target_kp + 0.02
        pred_kp_dirty_pad = pred_kp_clean.clone()
        pred_kp_dirty_pad[0, 7:] = 999.0  # huge jump across padding boundary t=6 -> t=7

        fps = torch.tensor([60.0, 30.0], dtype=torch.float32)
        pred_vel = torch.zeros_like(pred_kp_clean)
        pred_acc = torch.zeros_like(pred_kp_clean)
        pred_contact = torch.zeros((2, 10, 4), dtype=torch.float32)

        terms_a = loss_fn.prepare_inputs(
            pred_position=inputs["position"],
            pred_rotation=inputs["rotation"],
            target_position=inputs["position"],
            target_rotation=inputs["rotation"],
            pred_canonical_pose=pred_kp_clean - pred_kp_clean[:, :, [11]].mean(dim=-2, keepdim=True),
            target_human_kp_3d=target_kp,
            padding_mask=pad_mask,
            pred_world_kp_3d=pred_kp_clean,
            pred_vel_3d=pred_vel,
            pred_acc_3d=pred_acc,
            pred_static_contact_logits=pred_contact,
            frame_rate_hz=fps,
        )
        terms_b = loss_fn.prepare_inputs(
            pred_position=inputs["position"],
            pred_rotation=inputs["rotation"],
            target_position=inputs["position"],
            target_rotation=inputs["rotation"],
            pred_canonical_pose=pred_kp_dirty_pad - pred_kp_dirty_pad[:, :, [11]].mean(dim=-2, keepdim=True),
            target_human_kp_3d=target_kp,
            padding_mask=pad_mask,
            pred_world_kp_3d=pred_kp_dirty_pad,
            pred_vel_3d=pred_vel,
            pred_acc_3d=pred_acc,
            pred_static_contact_logits=pred_contact,
            frame_rate_hz=fps,
        )
        out_a = loss_fn(terms_a)
        out_b = loss_fn(terms_b)
        for key in (
            "world_kp_3d",
            "pva_velocity",
            "pva_acceleration",
            "kinematic_velocity_consistency",
            "kinematic_acceleration_consistency",
            "static_contact",
            "total",
        ):
            assert key in out_a
            torch.testing.assert_close(out_a[key], out_b[key], atol=1e-6, rtol=1e-6)

        metrics = PLCSMetrics(
            position_threshold_m=0.5,
            angle_threshold_deg=15.0,
            predict_canonical_pose=False,
            predict_world_pose=True,
        )
        batch_m = metrics.update(
            inputs["position"],
            inputs["rotation"],
            inputs["position"],
            inputs["rotation"],
            padding_mask=pad_mask,
            pred_world_kp_3d=pred_kp_dirty_pad,
            target_world_kp_3d=target_kp,
            frame_rate_hz=fps,
        )
        epoch_m = metrics.compute()
        assert "world_mpjpe_m" in batch_m and "pa_mpjpe_m" in epoch_m
        assert "mpjve_mps" in epoch_m and "mpjae_mps2" in epoch_m
        assert abs(epoch_m["world_mpjpe_m"] - math.sqrt(3.0 * 0.02**2)) < 1e-4

    def test_bf16_autocast_accepts_128_orthonormal_rotations_and_preserves_skeleton(
        self,
    ) -> None:
        """Finding #1: bf16-mixed must run camera validation & lifting in FP32."""
        from src.tasks.plcs.geometry.monocular_camera_bbox import so3_exp_map
        from src.utils.geometry.skeleton import compute_bone_lengths

        gen = torch.Generator().manual_seed(7)
        omega = torch.randn((128, 3), generator=gen) * 1.5
        R_128 = so3_exp_map(omega)  # exact FP32 orthonormal SO(3)
        C_128 = torch.tensor([0.0, -18.0, 4.0]).expand(128, 3).clone()
        fx_128 = torch.full((128,), 1100.0)
        fy_128 = torch.full((128,), 1100.0)
        cx_128 = torch.full((128,), 640.0)
        cy_128 = torch.full((128,), 360.0)
        raw = _synthetic_monocular_inputs(batch_size=2, seq_len=5)
        model = PLCSMonocularGVHMRModel(
            hidden_dim=64,
            num_layers=2,
            num_heads=4,
            mlp_ratio=2.0,
            dropout=0.0,
            sliding_window_len=8,
            enable_pva_heads=True,
        ).eval()

        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            # All 128 valid rotations must pass camera validation under BF16 autocast.
            kp_probe = torch.zeros((128, 1, 17, 3), dtype=torch.bfloat16)
            kp_probe[..., 11, 0] = -0.15
            kp_probe[..., 12, 0] = 0.15
            uv, in_front = project_world_coco17_to_pixel(
                kp_probe,
                R_w2c=R_128,
                C_w=C_128,
                fx=fx_128,
                fy=fy_128,
                cx0=cx_128,
                cy0=cy_128,
            )
            assert uv.dtype == torch.float32
            assert torch.isfinite(uv).all()
            assert in_front.shape == (128, 1, 17)

            out = model(
                kp2d_norm=raw["kp2d_norm"],
                cliffcam=raw["cliffcam"],
                cam_feat=raw["cam_feat"],
                bbx_xys=raw["bbx_xys"],
                frame_observed=raw["frame_observed"],
                padding_mask=raw["padding_mask"],
                camera_R_in=raw["camera_R_in"],
                camera_C_in=raw["camera_C_in"],
                camera_f_in=raw["camera_f_in"],
                camera_cx_in=raw["camera_cx_in"],
                camera_cy_in=raw["camera_cy_in"],
            )
        assert out["world_kp_3d"].dtype == torch.float32
        assert torch.isfinite(out["world_kp_3d"]).all()
        compute_bone_lengths(out["world_kp_3d"]).require_valid("bf16 world_kp_3d")
