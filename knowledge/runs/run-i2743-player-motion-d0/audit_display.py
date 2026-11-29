"""Audit the production display/export math against the frozen D0 validation rows."""

import argparse
import itertools
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
from geometry import angle_difference, render_rotation, rotation_z
from inputs import (
    BENCHMARK,
    check_hash,
    clip_artifact,
    freeze,
    json_bytes,
    read_json,
    read_scene,
    sha256,
)
from scipy.spatial.transform import Rotation

from src.submodules.vendor.gvhmr.body_model import load_smpl_faces
from src.tennis_scene.motion_alignment.mesh_placement import interpolate_rotations
from src.tennis_scene.pipeline.frame_sampling import sampled_frame_indices
from src.tennis_scene.visualization.blender.export.gaps import fill_short_gaps
from src.tennis_scene.visualization.rendering.smpl_court import (
    load_smpl_joint_regressor,
    smpl_vertices_to_court,
)
from src.tennis_scene.visualization.rendering.tennis_scene_renderer import (
    TennisSceneRenderer,
    TennisSceneStyle,
)
from src.utils.rendering.camera_view import CameraController

BUNDLE = Path(__file__).parent
FACES = Path("ckpt/body_models/smplh/neutral/model.npz")
REGRESSOR = Path("ckpt/body_models/gvhmr/smpl_neutral_J_regressor.pt")
SMPLX = Path("ckpt/body_models/smplx/SMPLX_NEUTRAL.npz")
BLENDER_YAML = Path("src/tennis_scene/configs/blender_export.yaml")
MESH_EQUAL_ATOL_M = 2e-5


def make_renderer() -> TennisSceneRenderer:
    return TennisSceneRenderer(
        TennisSceneStyle(
            player_representation="smpl",
            theme="dark",
            show_player_trail=False,
            show_player_shadow=False,
        ),
        smpl_faces_path=FACES.resolve(),
        smpl_joint_regressor_path=REGRESSOR.resolve(),
        camera=CameraController(),
    )


def dispatch_mask(
    renderer: TennisSceneRenderer, stored: dict[str, np.ndarray]
) -> np.ndarray:
    """Run the real per-frame renderer branch with mesh/skeleton draw-call sinks."""
    expected = stored["player_smpl_valid"]
    player_count, frames = expected.shape
    called = np.zeros_like(expected)
    markers = np.zeros((player_count, frames, 1, 3), dtype=int)
    markers[:, :, 0, 0] = np.arange(player_count)[:, None]
    markers[:, :, 0, 1] = np.arange(frames)
    view = SimpleNamespace(**stored)

    def mesh_sink(_ax, vertices, **_style):
        p, f = vertices[0, :2]
        if called[p, f]:
            raise ValueError("A mesh was submitted twice")
        called[p, f] = True

    renderer._mesh_renderer.render_3d = mesh_sink
    renderer._build_players_smpl_vertices_court = lambda _scene: markers
    renderer.coco_renderer.render_3d = lambda *_args, **_kwargs: None
    axis = SimpleNamespace(text=lambda *_a, **_k: None)
    for frame in range(frames):
        renderer._render_players_v2(axis, view, frame)
    np.testing.assert_array_equal(called, expected)
    return called


def world_samples(
    scene: dict[str, np.ndarray],
    local: np.ndarray,
    p: int,
    f: list[int],
    reg: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    raw = np.asarray(local[p, f])
    yaw = scene["player_yaw"][p, f]
    compensation = scene["smpl_global_orient"][p, f]
    root = scene["player_position"][p, f]
    rotation = render_rotation(yaw, compensation)
    actual = smpl_vertices_to_court(
        raw[None], compensation[None], root[None], yaw[None], reg
    )[0]
    local_root = np.einsum("v,tvc->tc", reg[0], raw)
    expected = (raw - local_root[:, None]) @ rotation.swapaxes(-1, -2) + root[:, None]
    np.testing.assert_allclose(actual, expected, rtol=0, atol=MESH_EQUAL_ATOL_M)
    return actual, rotation


def rotation_events(
    raw: dict[str, np.ndarray],
    local: np.ndarray,
    jumps: list[dict[str, Any]],
    reg: np.ndarray,
) -> list[dict[str, Any]]:
    results = []
    for event in jumps:
        a, b = event.get("span_for_measurement", [event["start"], event["stop"] - 1])
        p = event["player_index"]
        entry = {"class": event["class"], "player": event["player"], "frames": [a, b]}
        if not raw["player_smpl_valid"][p, [a, b]].all():
            results.append({**entry, "unavailable": "endpoint_has_no_saved_mesh"})
            continue
        xyz, rotation = world_samples(raw, local, p, [a, b], reg)
        so3 = np.rad2deg(Rotation.from_matrix(rotation[1] @ rotation[0].T).magnitude())
        yaw = raw["player_yaw"][p, [a, b]]
        forward = np.arctan2(rotation[:, 1, 2], rotation[:, 0, 2])
        if "so3_deg" in event:
            np.testing.assert_allclose(so3, event["so3_deg"], rtol=0, atol=1e-5)
        results.append(
            {
                **entry,
                "rendered_body_so3_step_deg": float(so3),
                "raw_left_yaw_linear_deg": float(abs(np.rad2deg(yaw[1] - yaw[0]))),
                "front_horizontal_norm": np.linalg.norm(
                    rotation[:, :2, 2], axis=-1
                ).tolist(),
                "front_circular_step_deg": float(
                    abs(np.rad2deg(angle_difference(forward[1], forward[0])))
                ),
                "world_vertex_rms_step_m": float(
                    np.sqrt(np.mean(np.sum(np.diff(xyz, axis=0) ** 2, axis=-1)))
                ),
            }
        )
    return results


def gap_geometry(
    raw: dict[str, np.ndarray],
    local: np.ndarray,
    gaps: list[dict[str, Any]],
    reg: np.ndarray,
    edges: np.ndarray,
    cap: int,
) -> list[dict[str, Any]]:
    results = []
    for gap in gaps:
        a, b, p = gap["start"], gap["stop"], gap["player_index"]
        if not gap["internal"] or gap["n"] > cap:
            continue
        endpoints, rotations = world_samples(raw, local, p, [a - 1, b], reg)
        values = np.zeros((gap["n"] + 2, *endpoints.shape[1:]), dtype=np.float32)
        values[[0, -1]] = endpoints
        original_mask = raw["player_smpl_valid"][p, a - 1 : b + 1]
        filled = fill_short_gaps(values, original_mask, max_gap_frames=cap)
        assert filled.valid.all()
        relative = Rotation.from_matrix(rotations[1] @ rotations[0].T)
        weights = np.arange(1, gap["n"] + 1) / (gap["n"] + 1)
        directions = np.diff(filled.values[:, edges, :], axis=2)[:, :, 0, :]
        lengths = np.linalg.norm(directions, axis=-1)
        baseline = lengths[0] * (1 - weights[:, None]) + lengths[-1] * weights[:, None]
        # Compare actual world-mesh edges to the weighted endpoint lengths.
        # Local articulation can also change, so record rigid-root contraction separately.
        support = (baseline > 1e-5).all(0)
        ratios = lengths[1:-1, support] / baseline[:, support]
        midpoint = int(np.argmin(np.abs(weights - 0.5)))
        rigid_matrix = (1 - weights[midpoint]) * rotations[0] + weights[
            midpoint
        ] * rotations[1]
        results.append(
            {
                "player": gap["player"],
                "gap": [a, b],
                "n": gap["n"],
                "d0_eligible_020": gap["eligible_020"],
                "d0_blocked": gap["blocked"],
                "endpoint_so3_deg": float(np.rad2deg(relative.magnitude())),
                "frame": a + midpoint,
                "supported_edges": int(support.sum()),
                "edge_length_ratio_p05_p50_p95": np.percentile(
                    ratios[midpoint], [5, 50, 95]
                ).tolist(),
                "min_singular_value_of_linear_root_mix": float(
                    np.linalg.svd(rigid_matrix, compute_uv=False).min()
                ),
            }
        )
    return results


def sampling_evidence(
    root: Path, clip: dict[str, Any], raw: dict[str, np.ndarray]
) -> dict[str, Any]:
    placed = clip_artifact(root, clip, "body_placement")
    gv = clip_artifact(root, clip, "gvhmr")
    sel = clip_artifact(root, clip, "body_view_selection")
    if gv.doc["dependencies"]["selection"] != clip["components"]["body_view_selection"]:
        raise ValueError("GVHMR does not refer to the frozen body requests")
    n = int(raw["num_frames"])
    grid = sampled_frame_indices(n, clip["fps"], max_frames=n)
    increments: Counter[int] = Counter()
    ids = raw["player_track_ids"].tolist()
    valid = raw["player_smpl_valid"]
    bounds = np.zeros_like(valid)
    verified = sample_count = segments = 0
    max_error = 0.0
    for body, view in zip(gv.payload["bodies"], sel.payload["selections"], strict=True):
        if (body["person_id"], body["camera_id"]) != (
            view["person_id"],
            view["camera_id"],
        ):
            raise ValueError("Body selection and GVHMR player/camera axes differ")
        p = ids.index(body["person_id"])
        for segment, request in zip(body["segments"], view["requests"], strict=True):
            segments += 1
            source = gv.array(segment["source_frames"])
            np.testing.assert_array_equal(source, sel.array(request["source_frames"]))
            assert np.isin(source, grid).all()
            increments.update(np.diff(source).tolist())
            sample_count += len(source)
            a, b = int(source[0]), int(source[-1]) + 1
            bounds[p, a:b] = True
            f = np.flatnonzero(valid[p, a:b]) + a
            if not len(f):
                continue
            pose = gv.array(segment["parameters"]["body_pose"])
            replay = interpolate_rotations(pose, source, f)
            # Pose is stored as axis-angle; compare rotations to allow an equivalent branch.
            want = Rotation.from_rotvec(raw["smpl_body_pose"][p, f].reshape(-1, 3))
            got = Rotation.from_rotvec(replay.reshape(-1, 3))
            delta = (want.inv() * got).magnitude().max()
            max_error = max(max_error, float(delta))
            verified += len(f)
    assert not np.any(valid & ~bounds)
    assert verified == int(valid.sum())
    if max_error > 2e-5:
        raise ValueError("Archived pose does not match segment-local SLERP")
    missing_reason_is_body = placed.payload["players"]["diagnostics"]["segments"]
    assert segments == len(missing_reason_is_body)
    return {
        "segments": segments,
        "samples": sample_count,
        "sample_steps_in_source_frames": dict(increments),
        "verified_mesh_valid_pose_frames": verified,
        "max_local_rotation_error_rad": max_error,
        "observed_without_body_segment": int((raw["player_observed"] & ~bounds).sum()),
    }


def representation_checks() -> dict[str, float]:
    t = np.array([20, 22])
    values = np.deg2rad([[0, 0, 179], [0, 0, -179]]).astype(np.float32)
    dense = Rotation.from_rotvec(interpolate_rotations(values, t, np.arange(20, 23)))
    arc = float(np.rad2deg((dense[0].inv() * dense[1]).magnitude()))
    np.testing.assert_allclose(arc, 1, rtol=0, atol=2e-5)
    # Axis-angle equivalents differ by one turn, producing opposite signed
    # quaternions before canonicalization.
    opposite = np.deg2rad([[0, 0, 40], [0, 0, 400]]).astype(np.float32)
    quaternions = Rotation.from_rotvec(opposite).as_quat()
    np.testing.assert_allclose(quaternions[0], -quaternions[1], atol=2e-7)
    interp = Rotation.from_rotvec(interpolate_rotations(opposite, t, np.arange(20, 23)))
    step = float(np.rad2deg((interp[0].inv() * interp[1]).magnitude()))
    np.testing.assert_allclose(step, 0, atol=2e-5)
    rigid = rotation_z(np.array([0.0, np.pi]))
    np.testing.assert_allclose(
        np.linalg.svd(rigid.mean(0), compute_uv=False), [1, 0, 0], atol=1e-12
    )
    return {"wrap_mid_step_deg": arc, "negative_quaternion_mid_step_deg": step}


def audit(root: Path, diagnosis: Path, output: Path) -> None:
    pinned = read_json(BUNDLE / "metrics.json")
    fixed = read_json(
        BUNDLE / "evaluation-manifest.json", pinned["evaluation_manifest_sha256"]
    )
    episodes = read_json(
        diagnosis / "episodes.json", pinned["artifacts_sha256"]["episodes.json"]
    )
    manifest = freeze(root)
    if (
        set(episodes) != set(fixed["splits"]["val"])
        or manifest["splits"] != fixed["splits"]
    ):
        raise ValueError("The audit expects the frozen validation clips")
    reg = load_smpl_joint_regressor(REGRESSOR.resolve())
    faces = load_smpl_faces(FACES.resolve())
    edges = np.unique(
        np.sort(
            np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), -1
        ),
        axis=0,
    )
    body_geometry = read_json(BUNDLE / "body-geometry.json")
    check_hash(FACES, body_geometry["smpl_faces_sha256"])
    check_hash(
        REGRESSOR,
        body_geometry["body_assets_sha256"]["smpl_smpl_neutral_joint_regressor"],
    )
    check_hash(SMPLX, body_geometry["body_assets_sha256"]["body_model"])
    from omegaconf import OmegaConf

    max_gap = int(OmegaConf.load(BLENDER_YAML).player_max_gap_frames)
    renderer = make_renderer()
    clips = []
    for clip in manifest["clips"]:
        clip_id = clip["clip_id"]
        if clip_id not in episodes:
            continue
        raw = read_scene(root, clip)
        valid = raw["player_smpl_valid"]
        dispatched = dispatch_mask(renderer, raw)
        pl = clip_artifact(root, clip, "body_placement")
        local = pl.array(pl.payload["players"]["vertices_local"], mmap=True)
        np.testing.assert_array_equal(
            valid, pl.array(pl.payload["players"]["smpl_valid"])
        )
        jumps = rotation_events(raw, local, episodes[clip_id]["jumps"], reg)
        gaps = gap_geometry(raw, local, episodes[clip_id]["gaps"], reg, edges, max_gap)
        mask = np.stack(
            [
                fill_short_gaps(
                    np.arange(len(row), dtype=np.float32), row, max_gap_frames=max_gap
                ).valid
                for row in valid
            ]
        )
        np.testing.assert_equal((mask & ~valid).sum(), sum(g["n"] for g in gaps))
        assert not np.any(valid & ~mask)
        clips.append(
            {
                "clip_id": clip_id,
                "player_frames": int(valid.size),
                "saved_mesh_valid": int(valid.sum()),
                "renderer_mesh_submissions": int(dispatched.sum()),
                "blender_default_mesh_valid": int(mask.sum()),
                "rotation_events": jumps,
                "filled_gaps": gaps,
                "gvhmr": sampling_evidence(root, clip, raw),
            }
        )
        print(
            f"{clip_id}: {len(jumps)} rotation events, {len(gaps)} filled gaps",
            flush=True,
        )
    events = list(itertools.chain.from_iterable(c["rotation_events"] for c in clips))
    gaps = list(itertools.chain.from_iterable(c["filled_gaps"] for c in clips))
    result = {
        "config_player_max_gap_frames": max_gap,
        "evaluation_manifest_sha256": sha256(BUNDLE / "evaluation-manifest.json"),
        "episodes_sha256": pinned["artifacts_sha256"]["episodes.json"],
        "source_sha256": {
            p: sha256(Path(p))
            for p in (
                "src/tennis_scene/motion_alignment/mesh_placement.py",
                "src/tennis_scene/pipeline/frame_sampling.py",
                "src/tennis_scene/pipeline/components/player_reconstruction.py",
                "src/tennis_scene/visualization/rendering/multiview.py",
                "src/tennis_scene/visualization/rendering/tennis_scene_renderer.py",
                "src/tennis_scene/visualization/rendering/smpl_court.py",
                "src/tennis_scene/visualization/player_view/bundle.py",
                "src/tennis_scene/visualization/blender/export/bundle.py",
                "src/tennis_scene/visualization/blender/export/gaps.py",
                "src/tennis_scene/visualization/blender/export/pointcache.py",
                "src/tennis_scene/visualization/blender/shots/reveal.py",
                "src/tennis_scene/visualization/blender/shots/common.py",
                "src/tennis_scene/scripts/export_blender.py",
                BLENDER_YAML.as_posix(),
            )
        },
        "representation_checks": representation_checks(),
        "wrap_events_with_mesh_endpoints": sum(
            e["class"] == "01_wrap_only" and "unavailable" not in e for e in events
        ),
        "physical_events_with_mesh_endpoints": sum(
            e["class"] != "01_wrap_only" and "unavailable" not in e for e in events
        ),
        "blender_default_filled_episodes": len(gaps),
        "blender_default_filled_frames": sum(g["n"] for g in gaps),
        "blender_default_fills_outside_d0_eligible_episodes": sum(
            not g["d0_eligible_020"] for g in gaps
        ),
        "blender_default_fills_outside_d0_eligible_frames": sum(
            g["n"] for g in gaps if not g["d0_eligible_020"]
        ),
        "clips": clips,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as f:
        f.write(json_bytes(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, default=BENCHMARK)
    parser.add_argument("--diagnosis", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    audit(args.benchmark, args.diagnosis, args.output)
