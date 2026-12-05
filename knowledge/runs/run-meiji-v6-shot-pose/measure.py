"""Measure candidate features and quality on the released V6 contact timeline."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.utils.geometry.triangulation import PinholeCamera
from src.utils.schema.player import COCO_KP_IDX, SMPLH_JOINT_IDX

VERSION = "v6_shot_pose_exploration.v1"
TORSO = (5, 6, 11, 12)
LEGS = (11, 12, 13, 14, 15, 16)
HIPS = (11, 12)
ANKLES = (15, 16)
NEAR = ((-0.05, 0.05),)
AT_CONTACT = ((0.0, 0.0),)
ROTATION = ((-0.25, -0.15), (-0.05, 0.05))
STEP = ((-0.25, -0.15), (0.05, 0.15))
PREP = ((-0.20, 0.0),)
QUALITY = ((-0.25, 0.15),)
MIN_CONFIDENCE = 0.30
MAX_RESIDUAL_1080P_PX = 20.0
MIN_COVERAGE = 0.80

SCENE_FIELDS = (
    "fps",
    "num_frames",
    "width",
    "height",
    "player_track_ids",
    "player_observed",
    "player_frame_global_id_index",
    "player_kp_3d",
    "player_kp_3d_vis",
    "human_kp_2d",
    "human_kp_vis",
    "player_smpl_valid",
    "smpl_body_pose",
    "ball_3d",
    "ball_3d_valid",
    "ball_vis",
    "ball_event_frame",
    "ball_event_kind",
    "ball_event_subtype",
    "ball_event_status",
    "ball_event_frame_uncertainty",
)
REVIEWED = {"human_reviewed", "human_corrected"}
RALLY_ERRORS = {"net_error", "out_long", "out_wide", "out_both"}


def json_file(path: Path):
    return json.loads(path.read_bytes())


def dump(path: Path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def sha(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def outcome(row):
    if row["eligibility_reason"] or row["status"] != "certain":
        return "unknown", row["eligibility_reason"] or "contact_not_certain"
    immediate = row["immediate"]
    routes = set(row["routes"])
    reviewed = bool(row["sources"]) and set(row["sources"]) <= REVIEWED
    if row["shot_type"].startswith("serve_"):
        if reviewed and any(route.startswith("outcome_gt_serve_") for route in routes):
            if immediate == "in":
                return "success", "reviewed_serve_in"
            if immediate == "fault":
                return "miss", "reviewed_serve_fault"
    else:
        if immediate == "legal" and routes == {"continued_play"}:
            return "success", "continued_play"
        if reviewed and routes == {"outcome_gt_terminal_cause"}:
            if immediate == "legal":
                return "success", "reviewed_unreturned"
            if immediate in RALLY_ERRORS:
                return "miss", immediate
    return "unknown", "outcome_unconfirmed"


def wrap(angle):
    return (angle + 180.0) % 360.0 - 180.0


def norm(vector):
    return np.linalg.norm(vector, axis=-1)


def knee_flexion(xyz, side):
    hip, knee, ankle = (
        COCO_KP_IDX[f"{side}_{name}"] for name in ("hip", "knee", "ankle")
    )
    upper, lower = xyz[:, hip] - xyz[:, knee], xyz[:, ankle] - xyz[:, knee]
    lengths = norm(upper) * norm(lower)
    cosine = np.divide(
        (upper * lower).sum(-1), lengths, out=np.zeros_like(lengths), where=lengths > 0
    )
    return np.where(
        (norm(upper) >= 0.10) & (norm(lower) >= 0.10),
        180.0 - np.degrees(np.arccos(np.clip(cosine, -1, 1))),
        np.nan,
    )


def azimuth(axis):
    return np.where(
        norm(axis) >= 0.12, np.degrees(np.arctan2(axis[:, 1], axis[:, 0])), np.nan
    )


def phases(frame, fps, bounds):
    return [
        frame + np.arange(int(np.ceil(low * fps)), int(np.floor(high * fps)) + 1)
        for low, high in bounds
    ]


def select(signal, frames, valid):
    indices = frames.clip(0, len(signal) - 1)
    mask = (frames == indices) & valid[indices]
    return signal[indices[mask]], mask


def coverage_ok(mask):
    return bool(len(mask) and mask.mean() >= MIN_COVERAGE)


def circular_median(x):
    return wrap(x[0] + np.median(wrap(x - x[0])))


@dataclass
class Signal:
    data: np.ndarray
    joints: tuple[int, ...]
    phases: tuple[tuple[float, float], ...]
    kind: str = "median"
    needs_ball: bool = False

    @property
    def circular(self):
        return self.kind in ("rotation", "peak")

    def sample(self, frame, fps, mask):
        valid = mask & np.isfinite(self.data.reshape(len(mask), -1)).all(-1)
        if not (0 <= frame < len(valid) and valid[frame]):
            return None, "contact_input_missing"
        windows = phases(frame, fps, self.phases)
        if self.kind == "peak":
            [window] = windows
            return self.peak(frame, fps, valid, window)
        parts = [select(self.data, window, valid) for window in windows]
        if any(not coverage_ok(available) for _, available in parts):
            return None, "window_input_missing"
        values = [part for part, _ in parts]
        if self.kind == "rotation":
            return float(
                abs(wrap(circular_median(values[1]) - circular_median(values[0])))
            ), None
        if self.kind == "step":
            movement = np.median(values[1], axis=0) - np.median(values[0], axis=0)
            return float(norm(movement).max()), None
        return float(np.median(values[0])), None

    def peak(self, frame, fps, valid, window):
        # A centred slope over about 67 ms at V6 FPS.
        radius = max(1, round(fps / 30))
        neighbourhood = window[:, None] + np.arange(-radius, radius + 1)
        bounded = neighbourhood.clip(0, len(valid) - 1)
        available = ((neighbourhood == bounded) & valid[bounded]).all(-1)
        if not coverage_ok(available):
            return None, "window_input_missing"
        if not available.all():
            # The highest velocity might lie in an unobserved part of the search window.
            return None, "peak_search_gap"
        spans = self.data[bounded]
        delta = np.abs(wrap(spans[:, -1] - spans[:, 0]))
        peak = int(np.argmax(delta))
        if peak in (0, len(window) - 1):
            return None, "peak_at_search_boundary"
        return float(1000.0 * (window[peak] - frame) / fps), None


def signals_for(xyz, ball):
    hip = xyz[:, HIPS, :].mean(axis=1)
    shoulder = xyz[:, (5, 6), :].mean(axis=1)
    axis = shoulder - hip
    tilt = np.degrees(np.arctan2(norm(axis[:, :2]), axis[:, 2]))
    tilt[norm(axis) < 0.20] = np.nan
    shoulders = azimuth((xyz[:, 6] - xyz[:, 5])[:, :2])
    hips = azimuth((xyz[:, 12] - xyz[:, 11])[:, :2])
    knees = [knee_flexion(xyz, side) for side in ("left", "right")]
    return {
        "knee_flexion_deg": Signal(np.mean(knees, axis=0), LEGS, NEAR),
        "trunk_lean_deg": Signal(tilt, TORSO, NEAR),
        "shoulder_rotation_deg": Signal(shoulders, TORSO, ROTATION, "rotation"),
        "shoulder_hip_twist_deg": Signal(abs(wrap(shoulders - hips)), TORSO, NEAR),
        "ball_pelvis_xy_m": Signal(
            norm((ball - hip)[:, :2]), HIPS, AT_CONTACT, needs_ball=True
        ),
        "ball_above_pelvis_m": Signal(
            (ball - hip)[:, 2], HIPS, AT_CONTACT, needs_ball=True
        ),
        "ankle_excursion_m": Signal(xyz[:, ANKLES, :2], ANKLES, STEP, "step"),
        "rotation_peak_ms": Signal(shoulders, TORSO, PREP, "peak"),
    }


def load_scene(root, item):
    archive = item["exports"]["scene/scene"]
    metadata_entry = item["exports"]["scene/metadata"]
    meta_bytes = (root / metadata_entry["path"]).read_bytes()
    if sha(meta_bytes) != metadata_entry["sha256"]:
        raise ValueError(f"Scene metadata changed for {item['clip_id']}")
    metadata = json.loads(meta_bytes)
    if (
        metadata["dataset_clip_id"] != item["clip_id"]
        or metadata["scene_schema_version"] != 5
    ):
        raise ValueError(
            f"Unexpected clip or SceneResult version for {item['clip_id']}"
        )
    with np.load(root / archive["path"], allow_pickle=False) as entries:
        # Read the named fields through ZIP CRC checks without decompressing the vertices.
        arrays = {key: entries[key] for key in SCENE_FIELDS}
    if (
        int(arrays["num_frames"]) != item["frames"]
        or float(arrays["fps"]) != item["fps"]
    ):
        raise ValueError(f"Scene timeline changed for {item['clip_id']}")
    return arrays, metadata


def cameras_for(metadata):
    reference = metadata["court_reference"]
    return {
        cam: PinholeCamera(
            cam, np.asarray(fit["K"]), np.asarray(fit["R"]), np.asarray(fit["t"])
        )
        for cam, fit in zip(
            reference["camera_ids"], reference["camera_fits"], strict=True
        )
    }


def verify_contacts(arrays, metadata, rows):
    labels = metadata["ball_events"]
    frames, kinds, types, statuses, widths = (
        arrays["ball_event_" + key]
        for key in ("frame", "kind", "subtype", "status", "frame_uncertainty")
    )
    shots = kinds == labels["classes"].index("shot")
    released = Counter(
        (
            int(frame),
            labels["subtypes"][subtype],
            labels["statuses"][status],
            int(width),
        )
        for frame, subtype, status, width in zip(
            frames[shots], types[shots], statuses[shots], widths[shots], strict=True
        )
    )
    analytics = Counter(
        (row["frame"], row["shot_type"], row["status"], row["frame_uncertainty"])
        for row in rows
    )
    if released != analytics:
        raise ValueError(
            f"Analytics and SceneResult shot labels disagree for {rows[0]['clip']}"
        )


def projections(arrays, metadata, cameras):
    pixel_size = np.array([float(arrays["width"]), float(arrays["height"])])
    measured = arrays["human_kp_2d"] * pixel_size
    uv_front = [
        cameras[cam].project(arrays["player_kp_3d"]) for cam in metadata["camera_ids"]
    ]
    projected, front = (
        np.stack(column, axis=1) for column in zip(*uv_front, strict=True)
    )
    confidence = arrays["human_kp_vis"]
    visible = (
        (confidence >= MIN_CONFIDENCE)
        & np.isfinite(measured).all(-1)
        & (measured >= 0).all(-1)
        & (measured < pixel_size).all(-1)
    )
    residual = norm(projected - measured)
    good = visible & front & (residual <= MAX_RESIDUAL_1080P_PX * pixel_size[1] / 1080)
    return measured, visible, projected, front, residual, good


def robust_quantiles(values, q=(25, 50, 75, 90)):
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    return (
        [float(x) for x in np.percentile(finite, q)] if len(finite) else [None] * len(q)
    )


def near_jitter(signal, frame, fps, mask):
    data = signal.data
    back, mid, forward = data[:-2], data[1:-1], data[2:]
    if signal.circular:
        residual = abs(wrap(wrap(forward - mid) + wrap(back - mid))) / 2
    else:
        residual = abs(mid - (back + forward) / 2)
        if signal.kind == "step":
            residual = norm(residual).max(axis=-1)
    valid = mask[:-2] & mask[1:-1] & mask[2:]
    [indices] = phases(frame - 1, fps, QUALITY)
    values, _ = select(residual, indices, valid)
    return robust_quantiles(values, (90,))[0]


def evaluate(signal, frame, fps, raw, supported, width):
    value, reason = signal.sample(frame, fps, supported)
    raw_value, raw_reason = signal.sample(frame, fps, raw)
    around = [
        signal.sample(frame + step, fps, supported)[0]
        for step in range(-width, width + 1)
    ]
    all_anchors = all(item is not None for item in around)
    return {
        "value": value,
        "raw_available": raw_value is not None,
        "hold": (raw_reason or ("weak_views" if reason else None)),
        "all_anchors": all_anchors,
        "anchor_max_delta": max(abs(item - value) for item in around)
        if all_anchors
        else None,
        "jitter_p90": near_jitter(signal, frame, fps, supported),
    }


def shot_measurement(arrays, metadata, cameras, projection, row):
    group, evidence = outcome(row)
    result = {**row, "group": group, "outcome_evidence": evidence, "features": {}}
    frame, player = row["frame"], row["player_index"]
    if player is None:
        result["pose_hold"] = "hitter_unresolved"
        return result
    if arrays["player_track_ids"][player] != row["track_id"]:
        raise ValueError(f"Hitter row/track mismatch at {row['clip']} frame {frame}")
    if not (0 <= frame < int(arrays["num_frames"])):
        raise ValueError(f"Invalid contact frame at {row['clip']} frame {frame}")
    identity = arrays["player_frame_global_id_index"][player]
    if identity[frame] < 0:
        result["pose_hold"] = "scene_identity_unknown"
        return result
    same = (identity == identity[frame]) & arrays["player_observed"][player]
    fps = float(arrays["fps"])
    width = row["frame_uncertainty"]
    if width is None or not 0 <= width <= 10:
        raise ValueError(
            "Expected bounded annotation frame uncertainty on this release"
        )
    xyz = arrays["player_kp_3d"][player]
    real = arrays["player_kp_3d_vis"][player]
    _, visible, _, front, residual, agreeing = projection
    view_counts = agreeing[player].sum(axis=0)
    ball = arrays["ball_3d_valid"] & (arrays["ball_vis"].sum(axis=0) >= 2)
    result["smpl_valid_at_contact"] = bool(arrays["player_smpl_valid"][player, frame])
    result["ball_valid_at_contact"] = bool(ball[frame])
    result["scene_identity"] = metadata["player_identities"]["registry_ids"][
        identity[frame]
    ]
    [near] = phases(frame, fps, QUALITY)
    near = near[(near >= 0) & (near < len(xyz))]
    result["pose_hold"] = None
    if real[frame, HIPS].all():
        pelvis = xyz[frame, HIPS, :].mean(axis=0)
        by_distance = sorted(
            metadata["camera_ids"], key=lambda cam: norm(cameras[cam].center - pelvis)
        )
        result["cameras"] = {}
        for index, cam in enumerate(metadata["camera_ids"]):
            valid = real[frame, 5:]
            observed = visible[player, index, frame, 5:][valid]
            residuals = residual[player, index, frame, 5:][
                valid
                & visible[player, index, frame, 5:]
                & front[player, index, frame, 5:]
            ]
            result["cameras"][cam] = {
                "range": "near" if cam in by_distance[:2] else "far",
                "valid_joints": int(valid.sum()),
                "observed_joints": int(observed.sum()),
                "residuals_px": residuals.tolist(),
            }
    signals = signals_for(xyz, arrays["ball_3d"])
    for name, signal in signals.items():
        joints = list(signal.joints)
        raw = same & real[:, joints].all(-1)
        if signal.needs_ball:
            raw &= ball
        supported = raw & (view_counts[:, joints] >= 2).all(-1)
        evidence_by_frame = visible[player][:, near][:, :, joints]
        fitted = front[player][:, near][:, :, joints] & real[near][:, joints]
        errors = residual[player][:, near][:, :, joints]
        active = evidence_by_frame & fitted & same[near][None, :, None]
        reported = evaluate(signal, frame, fps, raw, supported, width)
        reported.update(
            {
                "weak_view_frac": float(
                    (view_counts[near][:, joints].min(-1) < 2).mean()
                ),
                "reprojection_p90_px": robust_quantiles(errors[active], (90,))[0],
            }
        )
        result["features"][name] = reported

    # The fitted model's local knee rotation magnitude checks plausibility only.
    # It is a different observable from the included COCO angle.
    knee_rows = [SMPLH_JOINT_IDX[f"{side}_knee"] - 1 for side in ("left", "right")]
    body_pose = arrays["smpl_body_pose"][player].reshape(len(xyz), -1, 3)
    smpl_knee = np.abs(wrap(np.degrees(norm(body_pose[:, knee_rows])))).mean(-1)
    smpl = arrays["player_smpl_valid"][player] & same
    [window] = phases(frame, fps, NEAR)
    coco = signals["knee_flexion_deg"].data
    common = (
        smpl
        & real[:, LEGS].all(-1)
        & (view_counts[:, LEGS] >= 2).all(-1)
        & np.isfinite(coco)
    )
    paired, paired_mask = select(abs(smpl_knee - coco), window, common)
    result["smpl_coco_knee_delta_deg"] = (
        float(np.median(paired)) if coverage_ok(paired_mask) else None
    )
    return result


def measure(root, capture_path, output):
    contacts_bytes = capture_path.read_bytes()
    capture = json.loads(contacts_bytes)
    manifest_bytes = (root / "manifest.json").read_bytes()
    if sha(manifest_bytes) != capture["manifest_sha256"]:
        raise ValueError("Scene release and analytics manifest disagree")
    items = {item["clip_id"]: item for item in json.loads(manifest_bytes)["clips"]}
    clip_rows = {}
    for row in capture["rows"]:
        clip_rows.setdefault(row["clip"], []).append(row)
    if items.keys() != clip_rows.keys():
        raise ValueError("Scene and contact clip inventories disagree")
    data = []
    field_digests = []
    for key, rows in sorted(clip_rows.items()):
        item = items[key]
        if {row["scene_sha256"] for row in rows} != {
            item["exports"]["scene/scene"]["sha256"]
        }:
            raise ValueError(f"Analytics does not pin the active SceneResult at {key}")
        arrays, metadata = load_scene(root, item)
        verify_contacts(arrays, metadata, rows)
        cameras = cameras_for(metadata)
        projection = projections(arrays, metadata, cameras)
        field_digests.extend(sha(arrays[name].tobytes()) for name in SCENE_FIELDS)
        data.extend(
            shot_measurement(arrays, metadata, cameras, projection, row) for row in rows
        )
    output.mkdir(parents=True, exist_ok=True)
    dump(
        output / "shots.json",
        {
            "version": VERSION,
            "inputs": {
                **{key: value for key, value in capture.items() if key != "rows"},
                "contact_capture_sha256": sha(contacts_bytes),
                "selected_scene_arrays_sha256": sha(
                    "".join(field_digests).encode("ascii")
                ),
            },
            "rows": data,
        },
    )
    print(
        f"Measured {len(data)} contacts across {len(items)} clips: {dict(Counter(row['group'] for row in data))}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v6-dir", type=Path, required=True)
    parser.add_argument("--contacts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    measure(args.v6_dir, args.contacts, args.output)
