"""Small numeric and stage-accounting checks for the D0 bundle."""

import argparse
from pathlib import Path

import numpy as np
from episodes import JUMP_CAUSES, cutoff_frames, jump_episodes, mesh_episodes
from geometry import angle_difference, reference_heading, render_rotation, rotation_z
from inputs import json_bytes, read_json, sha256
from observations import GAP_CAUSES
from scipy.spatial.transform import Rotation


def reference_fixture() -> tuple[np.ndarray, ...]:
    xyz = np.zeros((1, 1, 17, 3))
    xyz[0, 0, [5, 6, 11, 12], 0] = [0.20, -0.20, 0.15, -0.15]
    xyz[0, 0, [5, 6, 11, 12], 2] = [1.4, 1.4, 1.0, 1.0]
    xyz[0, 0, :5] = [
        [0, -0.14, 1.7],
        [0.04, -0.10, 1.7],
        [-0.04, -0.10, 1.7],
        [0.07, 0, 1.7],
        [-0.07, 0, 1.7],
    ]
    measured = np.ones((1, 1, 17), bool)
    inliers = np.ones((1, 1, 4, 17), bool)
    confidence = np.full(inliers.shape, 0.8)
    residual = np.full(inliers.shape, 2.5)
    return xyz, measured, inliers, confidence, residual, np.zeros((1, 1), bool)


def gap_fixture(length: int, *, different: str = "") -> dict[str, np.ndarray]:
    one = np.ones((1, length + 2), bool)
    zero = ~one
    mesh = one.copy()
    mesh[0, 1:-1] = False
    arrays = {
        "mesh_valid": mesh,
        "root_valid": one,
        "heading_valid": one,
        "track_observed": one,
        "global_id": one.astype(int),
        "body_segment": one.astype(int),
        "id_ambiguous": zero.copy(),
        "frame_ambiguous": zero.copy(),
        "fragment_join": zero.copy(),
        "exit_proxy": zero.copy(),
        "gap_cause": np.where(mesh, 0, 5),
    }
    if different:
        arrays[different][0, -1] = (
            2 if different in {"global_id", "body_segment"} else True
        )
    return arrays


def jump_fixture(values: np.ndarray, reference: np.ndarray) -> dict[str, np.ndarray]:
    yaw = np.deg2rad(values)[None]
    n = len(values)
    return {
        "forward_rad": yaw,
        "left_axis_yaw_rad": yaw,
        "rotation_final": rotation_z(yaw[0])[None],
        "reference_rad": np.deg2rad(reference)[None],
        "reference_strong": np.ones((1, n), bool),
        "id_ambiguous": np.zeros((1, n), bool),
        "frame_ambiguous": np.zeros((1, n), bool),
        "fragment_join": np.zeros((1, n), bool),
        "body_segment": np.zeros((1, n), int),
        "global_id": np.zeros((1, n), int),
    }


def synthetic_checks() -> dict[str, bool]:
    np.testing.assert_allclose(
        np.rad2deg(angle_difference(np.deg2rad(-179), np.deg2rad(179))), 2
    )
    q = np.array([0.2, 0.4, -0.4, 0.8])
    np.testing.assert_allclose(
        Rotation.from_quat(q).as_matrix(), Rotation.from_quat(-q).as_matrix()
    )
    np.testing.assert_allclose(
        render_rotation(np.zeros(1), np.zeros((1, 3)))[0, :, 2], [0, -1, 0]
    )
    xyz, *support = reference_fixture()
    base = reference_heading(xyz, *support)
    np.testing.assert_allclose(base["reference_rad"], -np.pi / 2)
    assert base["reference_strong"].item()
    both = xyz.copy()
    both[..., [5, 6, 11, 12, 1, 2, 3, 4], :] = both[..., [6, 5, 12, 11, 2, 1, 4, 3], :]
    flipped = reference_heading(both, *support)
    np.testing.assert_allclose(flipped["reference_rad"], base["reference_rad"])
    np.testing.assert_allclose(
        np.abs(angle_difference(flipped["label_only_rad"], base["label_only_rad"])),
        np.pi,
    )
    assert flipped["face_sign_against_labels"].item()
    single = xyz.copy()
    single[..., [5, 6], :] = single[..., [6, 5], :]
    partial = reference_heading(single, *support)
    assert (
        partial["torso_label_conflict"].item()
        and not partial["reference_strong"].item()
    )

    fps, ids = 60000 / 1001, np.array([7])
    assert cutoff_frames(fps) == (12, 30)
    for n, expected in [
        (12, (True, True)),
        (13, (False, True)),
        (30, (False, True)),
        (31, (False, False)),
    ]:
        event = mesh_episodes(gap_fixture(n), fps, ids)[0]
        assert (event["eligible_020"], event["eligible_050"]) == expected
        assert np.isclose(event["seconds"], n / fps)
    for field in ("global_id", "body_segment", "id_ambiguous", "exit_proxy"):
        assert not mesh_episodes(gap_fixture(3, different=field), fps, ids)[0][
            "eligible_050"
        ]
    edge = gap_fixture(3)
    edge["mesh_valid"][0, 0] = False
    assert mesh_episodes(edge, fps, ids)[0]["blocked"] == ["clip_edge"]
    flip = np.r_[np.zeros(12), np.full(12, 172)]
    flip_events = jump_episodes(jump_fixture(flip, np.zeros_like(flip)), fps, ids)
    assert any(e["class"] == JUMP_CAUSES[1] for e in flip_events)
    turn = np.r_[np.zeros(12), np.linspace(0, 100, 7), np.full(12, 100)]
    turn_events = jump_episodes(jump_fixture(turn, turn), fps, ids)
    assert any(e["class"] == JUMP_CAUSES[3] for e in turn_events)
    return {
        "wrapped_179_to_minus179_is_two_degrees": True,
        "quaternion_sign_is_same_rotation": True,
        "neutral_renderer_forward_is_minus_court_y": True,
        "signed_geometry_survives_global_lr_swap": True,
        "partial_lr_swap_drops_strong_support": True,
        "gap_caps_and_identity_segment_exit_edges": True,
        "supported_turn_and_reversal_have_different_classes": True,
    }


def result_checks(output: Path) -> dict[str, object]:
    manifest = read_json(output / "evaluation-manifest.json")
    summary = read_json(output / "metrics.json")
    if summary["evaluation_manifest_sha256"] != sha256(
        output / "evaluation-manifest.json"
    ):
        raise ValueError("Unexpected evaluation manifest")
    for name, digest in summary["artifacts_sha256"].items():
        if sha256(output / name) != digest:
            raise ValueError(f"Unexpected diagnostic artifact {name}")
    windows = read_json(output / "windows.json")
    selected = {x["clip_id"] for x in windows}
    assert len(selected) <= 6 and selected <= set(manifest["splits"]["val"])
    assert not manifest["cross_split_source_frame_overlaps"]
    episodes = read_json(output / "episodes.json")
    with np.load(output / "player-frames.npz", allow_pickle=False) as archive:
        clip_ids, cause, valid = (
            archive[k] for k in ("clip_id", "gap_cause", "mesh_valid")
        )
        assert np.array_equal(cause == 0, valid)
        assert (
            set(clip_ids)
            == set(manifest["validation_diagnostic_clips"])
            == set(episodes)
        )
        assert set(clip_ids) <= set(manifest["splits"]["val"])
        np.testing.assert_array_equal(
            archive["mesh_valid"] & ~archive["root_valid"], False
        )
        assert np.all(np.isfinite(archive["rotation_final"][valid]))
        for clip in summary["clips"]:
            clip_id = clip["clip_id"]
            rows = clip_ids == clip_id
            assert (~valid[rows]).sum() == clip["mesh_gap_frames"]
            for i, name in enumerate(GAP_CAUSES[1:], 1):
                assert (cause[rows] == i).sum() == clip["cause"][name]["frames"]
            np.testing.assert_array_equal(
                np.unique(archive["frame"][rows]), np.arange(clip["frames"])
            )
        return {
            "validation_player_frames_checked": int(len(valid)),
            "mesh_missing_frames_checked": int((~valid).sum()),
            "only_validation_results_and_at_most_six_review_clips": True,
            "manifest_artifacts_and_cause_accounting_verified": True,
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result", type=Path)
    args = parser.parse_args()
    result = synthetic_checks()
    if args.result is not None:
        result.update(result_checks(args.result))
    print(json_bytes(result).decode(), end="")
