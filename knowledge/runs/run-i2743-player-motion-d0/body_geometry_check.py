"""Regenerate saved SMPL-X articulation on CPU without HMR or placement fitting."""

import argparse
import resource
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import torch
from geometry import render_rotation
from inputs import (
    BENCHMARK,
    check_hash,
    clip_artifact,
    freeze,
    json_bytes,
    read_scene,
    sha256,
)

from src.submodules.configuration import SmplAssetPaths
from src.submodules.models import SmplCoco17Reconstructor, SmplVertexReconstructor
from src.submodules.vendor.gvhmr.body_model import load_smpl_faces
from src.tennis_scene.pipeline.body_types import BodyParameters, NativeSMPLParameters


def check(
    root: Path, clip_id: str, faces_path: Path, sample_count: int
) -> dict[str, Any]:
    start = perf_counter()
    clip = next(
        c
        for c in freeze(root)["clips"]
        if c["clip_id"] == clip_id and c["split"] == "val"
    )
    placement = clip_artifact(root, clip, "body_placement")
    scene = read_scene(root, clip)
    placed = placement.payload["players"]
    geometry_identity = placement.doc["identity"]["settings"]["models"]["body"]
    if geometry_identity["architecture"] != "smplx_supermotion_smpl_coco17":
        raise ValueError("Expected pinned GVHMR SMPL-X body model")
    asset_refs = geometry_identity["assets"]
    assets = {key: Path(ref["path"]) for key, ref in asset_refs.items()}
    for key, path in assets.items():
        check_hash(path, asset_refs[key]["sha256"])
    body_path = assets["body_model"]
    if body_path.name != "SMPLX_NEUTRAL.npz" or body_path.parent.name != "smplx":
        raise ValueError("Body model must match the pinned neutral SMPL-X path")
    body_dir = body_path.parent.parent
    smpl_assets = SmplAssetPaths(
        **{
            key.removeprefix("smpl_"): path
            for key, path in assets.items()
            if key != "body_model"
        }
    )
    with np.load(body_path, allow_pickle=False) as smplx:
        smplx_shape = {"vertices": len(smplx["v_template"]), "faces": len(smplx["f"])}
    faces = load_smpl_faces(faces_path)
    reg = torch.load(
        smpl_assets.smpl_coco17_regressor, map_location="cpu", weights_only=True
    ).numpy()
    root_reg = torch.load(
        smpl_assets.smpl_neutral_joint_regressor, map_location="cpu", weights_only=True
    ).numpy()[0]
    mapping = torch.load(
        smpl_assets.smplx_to_smpl, map_location="cpu", weights_only=True
    )
    if (
        reg.shape != (17, 6890)
        or root_reg.shape != (6890,)
        or tuple(mapping.shape) != (6890, 10475)
        or faces.shape != (13776, 3)
        or np.min(faces) < 0
        or np.max(faces) >= 6890
        or not np.allclose(reg.sum(-1), 1, atol=1e-4)
        or not np.isclose(root_reg.sum(), 1, atol=1e-4)
    ):
        raise ValueError(
            "Saved SMPL-X/SMPL conversion, regressor or topology does not match"
        )
    vertices = SmplVertexReconstructor(body_dir, device="cpu", smpl_assets=smpl_assets)
    coco = SmplCoco17Reconstructor(body_dir, device="cpu", smpl_assets=smpl_assets)
    vertices.load()
    coco.load()
    load_s = perf_counter() - start

    stored_local = placement.array(placed["vertices_local"], mmap=True)
    valid = np.argwhere(scene["player_smpl_valid"])
    sample = valid[
        np.linspace(0, len(valid) - 1, min(len(valid), sample_count), dtype=int)
    ]
    count = len(sample)
    scales = np.array(
        [
            placed["diagnostics"]["players"][str(player)]["scale"]
            for player in scene["player_track_ids"]
        ]
    )
    squared_error, max_world_error, max_coco_error = [], [], []
    geometry_s = transform_s = 0.0
    for start_index in range(0, count, 32):
        p, f = sample[start_index : start_index + 32].T
        zero = np.zeros((len(p), 3), np.float32)
        parameters = BodyParameters(
            scene["smpl_body_pose"][p, f], zero, scene["smpl_betas"][p], zero
        )
        args = parameters.tensors()
        tick = perf_counter()
        mesh = vertices.reconstruct(args).numpy()
        fitted_coco = coco.reconstruct(args).numpy()
        geometry_s += perf_counter() - tick
        tick = perf_counter()
        root_joint = np.einsum("v,bvc->bc", root_reg, mesh)
        scale = scales[p, None, None]
        local = scale * (mesh - root_joint[:, None])
        rotation = render_rotation(
            scene["player_yaw"][p, f], scene["smpl_global_orient"][p, f]
        )
        t = scene["player_position"][p, f, None, :]
        court = local @ rotation.swapaxes(-2, -1) + t
        expected = stored_local[p, f] @ rotation.swapaxes(-2, -1) + t
        court_coco = (scale * (fitted_coco - root_joint[:, None])) @ rotation.swapaxes(
            -2, -1
        ) + t
        mesh_coco = np.einsum("jv,bvc->bjc", reg, court)
        transform_s += perf_counter() - tick
        delta = np.linalg.norm(court - expected, axis=-1)
        squared_error.append(np.mean(delta**2, axis=-1))
        max_world_error.append(delta.max())
        max_coco_error.append(np.linalg.norm(mesh_coco - court_coco, axis=-1).max())
    if max(max_world_error) > 5e-5:
        raise ValueError(
            f"CPU vertex replay parity error: {max(max_world_error):.8g} m"
        )
    return {
        "clip_id": clip_id,
        "fps": clip["fps"],
        "device": "cpu",
        "torch_threads": torch.get_num_threads(),
        "sample_player_frames": count,
        "sample_track_ids": sorted(
            set(scene["player_track_ids"][sample[:, 0]].tolist())
        ),
        "scales": dict(
            zip(map(str, scene["player_track_ids"]), scales.tolist(), strict=True)
        ),
        "body_assets_sha256": {key: ref["sha256"] for key, ref in asset_refs.items()},
        "smpl_faces_sha256": sha256(faces_path),
        "smplx_topology": smplx_shape,
        "converted_smpl_topology": {"vertices": int(reg.shape[1]), "faces": len(faces)},
        "body_pose_widths": {
            "archive": int(scene["smpl_body_pose"].shape[-1]),
            "gvhmr_smplx": BodyParameters.pose_width,
            "native_smpl_api": NativeSMPLParameters.pose_width,
        },
        "joint_map": "SMPL-X vertices -> pinned 6890x10475 conversion -> pinned 17x6890 COCO17 regressor",
        "root_centering": "row 0 of the pinned SMPL joint regressor",
        "max_vertex_error_m": float(max(max_world_error)),
        "rms_vertex_error_m": float(np.sqrt(np.mean(np.concatenate(squared_error)))),
        "max_coco17_mesh_vs_direct_error_m": float(max(max_coco_error)),
        "geometry_forward_s": geometry_s,
        "transform_and_compare_s": transform_s,
        "setup_s": load_s,
        "total_s": perf_counter() - start,
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "stored_vertex_array_bytes": stored_local.nbytes,
        "stored_vertex_verification": "sampled against hash-pinned placement metadata; no full vertex-array checksum pass",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, default=BENCHMARK)
    parser.add_argument("--clip", required=True)
    parser.add_argument(
        "--faces", type=Path, default=Path("ckpt/body_models/smplh/neutral/model.npz")
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sample-count", type=int, default=128)
    args = parser.parse_args()
    if args.sample_count < 1:
        parser.error("--sample-count must be positive")
    torch.set_num_threads(2)
    args.output.write_bytes(
        json_bytes(
            check(args.benchmark, args.clip, args.faces.resolve(), args.sample_count)
        )
    )
