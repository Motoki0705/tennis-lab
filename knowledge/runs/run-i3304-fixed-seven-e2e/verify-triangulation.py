"""Verify coordinates and categorical results in the fixed-seven E2E artifacts."""

import argparse
import json
from pathlib import Path

import numpy as np

from src.utils.checksum import dual_sha256

CLIPS = (
    "clip_027",
    "clip_037",
    "clip_007",
    "clip_030",
    "clip_041",
    "clip_022",
    "clip_035",
)
SKELETON_FIELDS = ("positions", "valid", "inliers", "reasons")
ID_FIELDS = ("player_ids", "local_track_ids")
THRESHOLD_M = 1e-6


def read_values(descriptor, ref, fields, payload_key=None):
    assert dual_sha256(descriptor) == ref["sha256"], descriptor
    doc = json.loads(descriptor.read_text())
    payload = doc["payload"]
    if payload_key is not None:
        payload = payload[payload_key]
    arrays = {}
    digests = {}
    for field in fields:
        filename = payload[field]["array"]
        path = descriptor.with_name(filename)
        digests[field] = dual_sha256(path)
        assert digests[field] == doc["arrays"][filename]["sha256"], path
        arrays[field] = np.load(path, allow_pickle=False)
    return doc, arrays, digests


def read_clip(root, arm, clip):
    scene_dir = (
        root
        / arm
        / "dataset/videos/video_000/clips"
        / clip
        / "annotations/tennis_scene"
    )
    index = json.loads((scene_dir / "scene.json").read_text())["artifacts"]
    tri_ref = index["player_triangulation"]
    tri_path = scene_dir / tri_ref["path"]
    doc, skeleton, skeleton_hashes = read_values(
        tri_path, tri_ref, SKELETON_FIELDS, "skeleton"
    )
    id_ref = doc["dependencies"]["identities"]
    _, ids, id_hashes = read_values(scene_dir / id_ref["path"], id_ref, ID_FIELDS)
    return skeleton | ids, skeleton_hashes | id_hashes, str(tri_path.relative_to(root))


def verify(root, clip):
    before, before_sha, before_path = read_clip(root, "before", clip)
    after, after_sha, after_path = read_clip(root, "after", clip)
    byte_equal = {
        field: before_sha[field] == after_sha[field]
        for field in ("valid", "inliers", "reasons", *ID_FIELDS)
    }
    assert all(byte_equal.values()), (clip, byte_equal)
    a = before["positions"]
    b = after["positions"]
    valid = before["valid"]
    assert a.shape == b.shape and a.dtype == b.dtype == np.float32
    assert valid.any() and np.isfinite(a[valid]).all() and np.isfinite(b[valid]).all()
    delta = b.astype(np.float64) - a.astype(np.float64)
    distance = np.linalg.norm(delta, axis=-1)
    component_delta = np.abs(delta).max(axis=-1)
    idx = np.unravel_index(np.where(valid, distance, -1).argmax(), distance.shape)
    player_row, frame, keypoint = map(int, idx)
    # The triangulation input groups observations along sorted unique nonnegative IDs.
    assignments = before["player_ids"]
    ids = np.unique(assignments[assignments >= 0])
    assert len(ids) == a.shape[0]
    changed = valid & (component_delta != 0)
    changed_components = valid[..., None] & (delta != 0)
    ulp_m = np.spacing(np.abs(a)).astype(np.float64)
    ratios = np.abs(delta) / ulp_m
    assert np.isfinite(ratios[valid]).all()
    over = []
    for index in map(tuple, np.argwhere(valid & (distance > THRESHOLD_M))):
        player, time, joint = map(int, index)
        over.append(
            {
                "player_id": int(ids[player]),
                "frame_zero_based": time,
                "coco17_zero_based": joint,
                "before_xyz_m": a[index].tolist(),
                "after_xyz_m": b[index].tolist(),
                "absolute_delta_xyz_m": np.abs(delta[index]).tolist(),
                "ulp_width_before_xyz_m": ulp_m[index].tolist(),
                "delta_in_baseline_ulps_xyz": ratios[index].tolist(),
                "euclidean_m": float(distance[index]),
            }
        )
    upper = (1, 2, 3, 4, 8, 16, 32, 64, 128, 256, 512)
    # Count integer boundary values in the <= bin, including non-integer ratios.
    changed_ratios = ratios[changed_components]
    counts = np.diff(
        [
            0,
            *(np.count_nonzero(changed_ratios <= x) for x in upper),
            len(changed_ratios),
        ]
    )
    return {
        "clip": f"video_000/{clip}",
        "valid_points": int(valid.sum()),
        "max_euclidean_m": float(distance[idx]),
        "max_abs_coordinate_m": float(component_delta[valid].max()),
        "max_abs_delta_xyz_m": np.max(np.abs(delta[valid]), axis=0).tolist(),
        "changed_valid_points": int(changed.sum()),
        "changed_valid_components": int(changed_components.sum()),
        "max_changed_component_ulp_ratio": float(ratios[valid].max()),
        "ulp_component_histogram": dict(
            zip([*map(str, upper), "overflow"], counts.tolist(), strict=True)
        ),
        "above_threshold_points": over,
        "valid_points_over_1um_euclidean": int(
            np.count_nonzero(valid & (distance > THRESHOLD_M))
        ),
        "valid_points_over_1um_any_coordinate": int(
            np.count_nonzero(valid & (component_delta > THRESHOLD_M))
        ),
        "max_point": {
            "player_row": player_row,
            "player_id": int(ids[player_row]),
            "frame_zero_based": frame,
            "coco17_zero_based": keypoint,
            "valid": bool(valid[idx]),
            "before_xyz_m": a[idx].tolist(),
            "after_xyz_m": b[idx].tolist(),
            "before_inliers": before["inliers"][
                player_row, :, frame, keypoint
            ].tolist(),
            "after_inliers": after["inliers"][player_row, :, frame, keypoint].tolist(),
            "before_reason": int(before["reasons"][idx]),
            "after_reason": int(after["reasons"][idx]),
        },
        "byte_equal": byte_equal,
        "before_sha256": before_sha,
        "after_sha256": after_sha,
        "before_descriptor": before_path,
        "after_descriptor": after_path,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    root = args.run_dir.resolve(strict=True)
    checks = [verify(root, clip) for clip in CLIPS]
    execution = root / "execution.json"
    receipt = {
        "execution_sha256": dual_sha256(execution),
        "experiment_heads": json.loads(execution.read_text())["heads"],
        "threshold_m": THRESHOLD_M,
        "valid_points": sum(row["valid_points"] for row in checks),
        "changed_valid_points": sum(row["changed_valid_points"] for row in checks),
        "max_changed_component_ulp_ratio": max(
            row["max_changed_component_ulp_ratio"] for row in checks
        ),
        "max_abs_delta_xyz_m": [
            max(row["max_abs_delta_xyz_m"][axis] for row in checks) for axis in range(3)
        ],
        "ulp_component_histogram": {
            bin_name: sum(row["ulp_component_histogram"][bin_name] for row in checks)
            for bin_name in checks[0]["ulp_component_histogram"]
        },
        "ulp_definition": "abs(after - before) / spacing(abs(before)) in float32; right-closed bins over changed valid components",
        "valid_points_over_1um_euclidean": sum(
            row["valid_points_over_1um_euclidean"] for row in checks
        ),
        "valid_points_over_1um_any_coordinate": sum(
            row["valid_points_over_1um_any_coordinate"] for row in checks
        ),
        "checks": checks,
    }
    (root / "triangulation-ulp.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n"
    )
    for row in checks:
        print(
            row["clip"],
            row["max_euclidean_m"],
            row["max_abs_coordinate_m"],
            row["valid_points_over_1um_euclidean"],
            row["valid_points_over_1um_any_coordinate"],
        )
        if row["valid_points_over_1um_euclidean"]:
            print(row["max_point"])
            print(
                "positions SHA-256",
                row["before_sha256"]["positions"],
                row["after_sha256"]["positions"],
            )
    print({key: value for key, value in receipt.items() if key != "checks"})
    if receipt["valid_points_over_1um_any_coordinate"]:
        raise SystemExit(
            "Triangulation exceeds 1 µm in at least one coordinate component"
        )


if __name__ == "__main__":
    main()
