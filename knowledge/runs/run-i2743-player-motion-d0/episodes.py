"""Validation-only grouping rules for mesh gaps and archived heading jumps."""

from collections import Counter
from collections.abc import Iterator
from typing import Any

import numpy as np
from geometry import angle_difference
from observations import GAP_CAUSES
from scipy.spatial.transform import Rotation

JUMP_CAUSES = (
    "01_wrap_only",
    "02_reversal_candidate",
    "03_segment_or_identity",
    "04_geometry_supported_turn",
    "unresolved_heading",
)
ADJACENT_JUMP_DEG = 55.0
WINDOW_JUMP_DEG = 75.0
WINDOW_S = 0.10
MIN_REVERSAL_DEG = 105.0
REFERENCE_AGREEMENT_DEG = 40.0
REFERENCE_OPPOSITE_DEG = 135.0
ARTIFICIAL_GAPS = (1, 3, 6, 12, 30)
ARTIFICIAL_CONTEXT = 6
ARTIFICIAL_WINDOW = max(ARTIFICIAL_GAPS) + 2 + 2 * ARTIFICIAL_CONTEXT


def runs(mask: np.ndarray) -> Iterator[tuple[int, int]]:
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return iter(zip(edges[::2].tolist(), edges[1::2].tolist(), strict=True))


def cutoff_frames(fps: float) -> tuple[int, int]:
    return round(0.20 * fps), round(0.50 * fps)


def supported_gap(
    table: dict[str, np.ndarray],
    p: int,
    start: int,
    stop: int,
) -> tuple[bool, list[str]]:
    frames = table["mesh_valid"].shape[1]
    if start == 0 or stop == frames:
        return False, ["clip_edge"]
    span = slice(start - 1, stop + 1)
    global_ids = table["global_id"][p, span]
    same_id = bool(global_ids[0] >= 0 and global_ids[-1] == global_ids[0])
    rejected = []
    if not same_id:
        rejected.append("v5_endpoints_unresolved_or_different")
    elif np.any(global_ids != global_ids[0]):
        rejected.append("v5_interval_unresolved_or_mixed")
    if (
        table["id_ambiguous"][p, span].any()
        or table["frame_ambiguous"][p, span].any()
        or table["fragment_join"][p, span].any()
        or (table["gap_cause"][p, span] == 2).any()
    ):
        rejected.append("association_or_fragment_ambiguity")
    if (
        table["body_segment"][p, span].min() < 0
        or np.ptp(table["body_segment"][p, span]) != 0
    ):
        rejected.append("body_segment_boundary")
    if table["exit_proxy"][p, span].any():
        rejected.append("out_of_view_or_image_edge_risk")
    if not table["track_observed"][p, [start - 1, stop]].all():
        rejected.append("missing_observed_anchor")
    return same_id, rejected


def mesh_episodes(
    table: dict[str, np.ndarray], fps: float, ids: np.ndarray
) -> list[dict[str, Any]]:
    n20, n50 = cutoff_frames(fps)
    results = []
    for p, valid in enumerate(table["mesh_valid"]):
        for start, stop in runs(~valid):
            same_id, rejected = supported_gap(table, p, start, stop)
            cause = table["gap_cause"][p, start:stop]
            causes = Counter(GAP_CAUSES[i] for i in cause)
            subtype = Counter(
                "root_heading_pose_unavailable"
                if not root
                else "heading_and_mesh_unavailable"
                if not heading
                else "mesh_pose_missing_with_root_and_heading"
                for root, heading in zip(
                    table["root_valid"][p, start:stop],
                    table["heading_valid"][p, start:stop],
                    strict=True,
                )
            )
            count = stop - start
            results.append(
                {
                    "player": int(ids[p]),
                    "player_index": p,
                    "start": start,
                    "stop": stop,
                    "n": count,
                    "seconds": count / fps,
                    "internal": start > 0 and stop < len(valid),
                    "v5_same_endpoint_id": same_id,
                    "blocked": rejected,
                    "eligible_020": count <= n20 and not rejected,
                    "eligible_050": count <= n50 and not rejected,
                    "cause_frames": dict(causes),
                    "field_state_frames": dict(subtype),
                }
            )
    return results


def stats_by_cause(
    table: dict[str, np.ndarray], fps: float
) -> dict[str, dict[str, Any]]:
    return {
        name: {
            "frames": sum(lengths),
            "seconds": sum(lengths) / fps,
            "episodes": len(lengths),
            "lengths_by_frames": dict(sorted(Counter(lengths).items())),
        }
        for code, name in enumerate(GAP_CAUSES[1:], 1)
        for lengths in [
            [
                stop - start
                for row in table["gap_cause"]
                for start, stop in runs(row == code)
            ]
        ]
    }


def degrees(value: Any) -> Any:
    return np.rad2deg(value)


def jump_episodes(
    table: dict[str, np.ndarray], fps: float, ids: np.ndarray
) -> list[dict[str, Any]]:
    results = []
    step = round(WINDOW_S * fps)
    for p, physical in enumerate(table["forward_rad"]):
        archived = table["left_axis_yaw_rad"][p]
        reference = np.where(
            table["reference_strong"][p], table["reference_rad"][p], np.nan
        )
        circular_raw = np.abs(degrees(angle_difference(archived[1:], archived[:-1])))
        linear_raw = np.abs(degrees(np.diff(archived)))
        linear_physical = np.abs(degrees(np.diff(physical)))
        delta = np.abs(degrees(angle_difference(physical[1:], physical[:-1])))
        wrap_storage = (linear_raw > 180) & (circular_raw < ADJACENT_JUMP_DEG)
        wrap_forward = (linear_physical > 180) & (delta < ADJACENT_JUMP_DEG)
        for f in np.flatnonzero(
            (wrap_storage | wrap_forward)
            & (np.isnan(delta) | (delta < ADJACENT_JUMP_DEG))
        ):
            results.append(
                {
                    "player": int(ids[p]),
                    "player_index": p,
                    "start": int(f),
                    "stop": int(f + 2),
                    "centre": int(f + 1),
                    "class": JUMP_CAUSES[0],
                    "seconds": 1 / fps,
                    "storage_wrap": bool(wrap_storage[f]),
                    "physical_wrap": bool(wrap_forward[f]),
                    "linear_archive_yaw_deg": float(linear_raw[f])
                    if np.isfinite(linear_raw[f])
                    else None,
                    "circular_archive_yaw_deg": float(circular_raw[f])
                    if np.isfinite(circular_raw[f])
                    else None,
                    "adjacent_motion_deg": float(delta[f])
                    if np.isfinite(delta[f])
                    else None,
                }
            )
        valid = np.isfinite(physical)
        flagged = [
            (int(f), int(f + 1)) for f in np.flatnonzero(delta >= ADJACENT_JUMP_DEG)
        ]
        for start, stop in runs(valid):
            window = physical[start:stop]
            motion = np.abs(degrees(angle_difference(window[step:], window[:-step])))
            flagged.extend(
                (start + int(f), start + int(f) + step)
                for f in np.flatnonzero(motion >= WINDOW_JUMP_DEG)
            )
        # Record fast reappearance across a short raw mesh gap as its own
        # observation interval. Interior motion cannot be attributed.
        for start, stop in runs(~valid):
            if (
                start > 0
                and stop < len(valid)
                and stop - start <= step
                and abs(degrees(angle_difference(physical[stop], physical[start - 1])))
                >= WINDOW_JUMP_DEG
            ):
                flagged.append((start - 1, stop))
        groups: list[list[tuple[int, int]]] = []
        for a, b in sorted(flagged):
            if groups and a <= groups[-1][-1][2]:
                prior_end = groups[-1][-1][2]
                groups[-1].append((a, b, max(b, prior_end)))
            else:
                groups.append([(a, b, b)])
        for group in groups:
            start, end = group[0][0], group[-1][2]
            best_a, best_b, _ = max(
                group,
                key=lambda row: (
                    abs(degrees(angle_difference(physical[row[1]], physical[row[0]]))),
                    -row[0],
                ),
            )
            motion = float(
                degrees(angle_difference(physical[best_b], physical[best_a]))
            )
            rot = table["rotation_final"][p, [best_a, best_b]]
            so3 = float(degrees(Rotation.from_matrix(rot[1] @ rot[0].T).magnitude()))
            segment = table["body_segment"][p, [start, end]]
            identity = table["global_id"][p, [start, end]]
            weak_id = (
                table["id_ambiguous"][p, start : end + 1].any()
                or table["frame_ambiguous"][p, start : end + 1].any()
            )
            geom = reference[[best_a, best_b]]
            errors = np.abs(degrees(angle_difference(physical[[best_a, best_b]], geom)))
            ref_motion = float(degrees(angle_difference(geom[1], geom[0])))
            reference_path = reference[best_a : best_b + 1]
            reference_steps = np.abs(
                degrees(angle_difference(reference_path[1:], reference_path[:-1]))
            )
            path_support = (
                np.isfinite(reference_path).sum()
                >= max(4, int(np.ceil(0.60 * len(reference_path))))
                and np.count_nonzero(reference_steps > ADJACENT_JUMP_DEG) == 0
            )
            label = JUMP_CAUSES[4]
            if (
                (segment[0] >= 0 and segment[1] >= 0 and segment[0] != segment[1])
                or (
                    identity[0] >= 0 and identity[1] >= 0 and identity[0] != identity[1]
                )
                or table["fragment_join"][p, start : end + 1].any()
            ):
                label = JUMP_CAUSES[2]
            elif not weak_id and valid[start : end + 1].all():
                if (
                    abs(motion) >= MIN_REVERSAL_DEG
                    and abs(ref_motion) <= 45
                    and errors.min() <= REFERENCE_AGREEMENT_DEG
                    and errors.max() >= REFERENCE_OPPOSITE_DEG
                ):
                    far_end = best_a if errors[0] > errors[1] else best_b
                    context = slice(
                        max(0, far_end - step), min(len(reference), far_end + step + 1)
                    )
                    disagreement = np.abs(
                        degrees(angle_difference(physical[context], reference[context]))
                    )
                    if np.count_nonzero(disagreement >= REFERENCE_OPPOSITE_DEG) >= 3:
                        label = JUMP_CAUSES[1]
                if (
                    path_support
                    and errors.max() <= REFERENCE_AGREEMENT_DEG
                    and abs(ref_motion) >= 55
                    and abs(
                        degrees(
                            angle_difference(np.deg2rad(motion), np.deg2rad(ref_motion))
                        )
                    )
                    <= 35
                ):
                    label = JUMP_CAUSES[3]
            results.append(
                {
                    "player": int(ids[p]),
                    "player_index": p,
                    "start": start,
                    "stop": end + 1,
                    "centre": best_b,
                    "span_for_measurement": [best_a, best_b],
                    "class": label,
                    "seconds": (end - start) / fps,
                    "change_deg": motion,
                    "so3_deg": so3,
                    "no_mesh_inside": bool(not valid[start : end + 1].all()),
                    "identity_ambiguous": bool(weak_id),
                    "reference_motion_deg": None
                    if not np.isfinite(ref_motion)
                    else ref_motion,
                    "endpoint_errors_deg": [
                        float(x) if np.isfinite(x) else None for x in errors
                    ],
                }
            )
    return sorted(results, key=lambda row: (row["start"], row["player"], row["class"]))


def artificial_windows(
    table: dict[str, np.ndarray], ids: np.ndarray
) -> list[dict[str, Any]]:
    both = np.isfinite(table["reference_rad"]) & np.isfinite(table["forward_rad"])
    error = np.abs(
        degrees(angle_difference(table["forward_rad"], table["reference_rad"]))
    )
    strong_match = table["reference_strong"] & both & (error <= REFERENCE_AGREEMENT_DEG)
    base = (
        table["mesh_valid"]
        & table["track_observed"]
        & (table["observed_views"] >= 3)
        & (table["num_measured_joints"] >= 13)
        & (table["mesh_reprojection_px"] <= 30)
        & ~table["frame_ambiguous"]
        & ~table["id_ambiguous"]
        & (table["global_id"] >= 0)
        & (table["body_segment"] >= 0)
        & ~table["fragment_join"]
        & np.isfinite(table["forward_rad"])
    )
    windows = []
    for p, row in enumerate(base):
        for start, stop in runs(row):
            # Fixed, non-overlapping windows keep score weighting reproducible.
            f = start
            while f + ARTIFICIAL_WINDOW <= stop:
                end = f + ARTIFICIAL_WINDOW
                s = slice(f, end)
                if (
                    np.ptp(table["body_segment"][p, s]) != 0
                    or np.ptp(table["global_id"][p, s]) != 0
                ):
                    f += 1
                    continue
                supported = int(strong_match[p, s].sum())
                windows.append(
                    {
                        "player": int(ids[p]),
                        "player_index": p,
                        "start": f,
                        "stop": end,
                        "injection_start": f + ARTIFICIAL_CONTEXT + 1,
                        "joint_heading_checks": supported,
                        "strong_heading_case": supported
                        >= round(0.60 * ARTIFICIAL_WINDOW),
                    }
                )
                f = end
    return windows
