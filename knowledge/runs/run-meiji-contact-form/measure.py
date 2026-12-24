"""Measure contact form candidates from all cameras and from disjoint camera pairs.

Two cameras that share no image see the same swing. Where their measures of one
contact disagree by as much as different contacts differ, the measure describes
the cameras rather than the player.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
from numpy.polynomial import polynomial

from src.tennis_scene.analytics.contact_form import accepted_contact, contact_form
from src.utils.geometry.body_angles import (
    inclination_from_vertical_deg,
    joint_flexion_deg,
)
from src.utils.geometry.triangulation import triangulate_multiview
from src.utils.schema.player import COCO_KP_IDX

SPLITS = (((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2)))
MIN_COVERAGE = 0.8
# A pair may lose a joint to another body: drop points far from the four-camera joint.
MAX_JOINT_DISAGREEMENT_M = 1.0
CONTACT_FORM = ("height_m", "front_m", "side_m", "speed_mps", "forward_speed_mps")


def joint(name: str) -> int:
    return int(COCO_KP_IDX[name])


def window(t: np.ndarray, low: float, high: float) -> np.ndarray:
    return np.flatnonzero((t >= low - 1e-9) & (t <= high + 1e-9))


def covered(values: np.ndarray, reduce: Any, minimum: float = MIN_COVERAGE) -> float:
    finite = np.isfinite(values)
    return float(reduce(values[finite])) if len(values) and finite.mean() >= minimum else np.nan


def velocity(t: np.ndarray, points: np.ndarray, at: float) -> float:
    """Speed at ``at`` from a quadratic fit."""
    ok = np.isfinite(points).all(-1)
    if not len(ok) or ok.mean() < MIN_COVERAGE or ok.sum() < 4:
        return np.nan
    slope = polynomial.polyder(polynomial.polyfit(t[ok], points[ok], 2))
    return float(np.linalg.norm(polynomial.polyval(at, slope)))


def smooth(values: np.ndarray, reduce: Any) -> np.ndarray:
    result = np.full(len(values), np.nan)
    for index in range(len(values)):
        near = values[max(0, index - 2) : index + 3]
        if np.isfinite(near).mean() >= 0.6:
            result[index] = reduce(near[np.isfinite(near)])
    return result


def circular_mean(degrees: np.ndarray) -> float:
    return float(np.degrees(np.angle(np.mean(np.exp(1j * np.radians(degrees))))))


def measures(joints: np.ndarray, contact: dict[str, Any], hand: str, start: int, moment: float) -> dict[str, float]:
    """All candidates of one contact. ``joints`` is (T, 17, 3) with NaN where unsupported."""
    fps = contact["fps"]
    t = (np.arange(start, start + len(joints)) - moment) / fps
    left_hip, right_hip = joints[:, joint("left_hip")], joints[:, joint("right_hip")]
    left, right = joints[:, joint("left_shoulder")], joints[:, joint("right_shoulder")]
    hips = (left_hip + right_hip) / 2
    near = window(t, -0.05, 0.05)
    lean = inclination_from_vertical_deg(hips, (left + right) / 2, min_length_m=0.2)
    knee = np.mean([
        joint_flexion_deg(
            joints[:, joint(f"{side}_hip")], joints[:, joint(f"{side}_knee")], joints[:, joint(f"{side}_ankle")],
            min_bone_m=0.1,
        ) for side in ("left", "right")
    ], axis=0)
    result = {
        "trunk_lean_deg": covered(lean[near], np.median),
        "knee_flexion_deg": covered(knee[near], np.median),
        "peak_knee_flexion_deg": covered(smooth(knee, np.median)[window(t, -0.6, -0.1)], np.max),
    }
    wrist = joints[:, joint(f"{hand}_wrist")]
    swing = window(t, -0.084, 0.01)
    result["hand_speed_mps"] = velocity(t[swing], wrist[swing], -0.017)

    def heading(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        axis = (b - a)[:, :2]
        axis = np.where(np.linalg.norm(axis, axis=1, keepdims=True) >= 0.12, axis, np.nan)
        along = hips[np.isfinite(hips[:, 1]), 1]
        towards_net = 1.0 if len(along) and np.median(along) < 0 else -1.0
        return np.degrees(np.arctan2(-axis[:, 1] * towards_net, axis[:, 0] * towards_net))

    backswing = window(t, -0.7, -0.1)
    shoulders, pelvis = (smooth(heading(*pair), circular_mean) for pair in ((left, right), (left_hip, right_hip)))
    result["shoulder_turn_deg"] = covered(np.abs(shoulders[backswing]), np.max)
    result["hip_shoulder_separation_deg"] = covered(
        np.abs((shoulders - pelvis + 180) % 360 - 180)[backswing], np.max
    )
    pairs = np.stack([left_hip, right_hip], axis=1).reshape(-1, 3)
    positions = [None if np.isnan(point).any() else point.tolist() for point in pairs]
    form, _ = contact_form(contact, {"start_frame": start, "positions": positions}, contact["frame"], fps)
    result |= {name: np.nan if form is None else getattr(form, name) for name in CONTACT_FORM}
    accepted = accepted_contact(contact)
    close = window(t, -0.05, 0.03)
    ok = np.isfinite(wrist[close]).all(-1)
    result["wrist_ball_m"] = np.nan
    if not isinstance(accepted, str) and ok.sum() >= 4 and ok.mean() >= MIN_COVERAGE:
        fitted = polynomial.polyval(0.0, polynomial.polyfit(t[close][ok], wrist[close][ok], 2))
        result["wrist_ball_m"] = float(np.linalg.norm(np.asarray(accepted[1]) - fitted))
    return result


def pair_joints(
    cameras: tuple[int, int], pixels: np.ndarray, scores: np.ndarray, projections: np.ndarray, full: np.ndarray
) -> np.ndarray:
    view = list(cameras)
    fit = triangulate_multiview(pixels[:, :, view], scores[:, :, view], projections[view], min_score=0.3)
    found = np.where(fit.valid[..., None], fit.points, np.nan)
    apart = np.linalg.norm(found - full, axis=-1, keepdims=True)
    return np.asarray(np.where(apart < MAX_JOINT_DISAGREEMENT_M, found, np.nan))


def measure_clip(match: Path, hands: dict[str, str], item: tuple[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    clip, contacts = item
    [archive] = (match / "clips" / clip / "scene" / "exports").glob("*/scene.npz")
    metadata = json.loads(archive.with_name("scene.metadata.json").read_text(encoding="utf-8"))
    projections = np.stack([
        np.asarray(camera["K"]) @ np.c_[np.asarray(camera["R"]), np.asarray(camera["t"]).reshape(3)]
        for camera in metadata["court_reference"]["camera_fits"]
    ])
    scene = np.load(archive)
    size = np.array([int(scene["width"]), int(scene["height"])])
    points, supported = scene["player_kp_3d"], scene["player_kp_3d_vis"]
    pixels, scores = scene["human_kp_2d"], scene["human_kp_vis"]
    rows = []
    for contact in contacts:
        slot, accepted = contact["slot"], accepted_contact(contact)
        moment = contact["frame"] if isinstance(accepted, str) else accepted[0] * contact["fps"]
        start, stop = max(0, int(moment) - 50), min(points.shape[1], int(moment) + 20)
        full = np.where(supported[slot, start:stop, :, None], points[slot, start:stop], np.nan).astype(float)
        observed = np.moveaxis(pixels[slot][:, start:stop].astype(float) * size, 0, 2)
        weights = np.moveaxis(scores[slot][:, start:stop].astype(float), 0, 2)
        hand = hands.get(contact["player"], "right")
        splits = [[pair_joints(cameras, observed, weights, projections, full) for cameras in split] for split in SPLITS]
        rows.append({
            "id": contact["id"], "subtype": contact["subtype"], "all": measures(full, contact, hand, start, moment),
            "splits": [[measures(joints, contact, hand, start, moment) for joints in split] for split in splits],
        })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--match-directory", type=Path, required=True)
    parser.add_argument("--contacts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    contacts = json.loads(args.contacts.read_text(encoding="utf-8"))
    swings: dict[str, Counter[str]] = defaultdict(Counter)
    clips: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for contact in contacts:
        clips[contact["clip"]].append(contact)
        one_handed = contact["subtype"] in ("groundstroke_forehand", "serve_overhead", "smash", "volley_forehand")
        if one_handed and contact["player"] and contact["landmark"] in ("left_wrist", "right_wrist"):
            swings[contact["player"]][contact["landmark"].removesuffix("_wrist")] += 1
    hands = {player: count.most_common(1)[0][0] for player, count in swings.items()}
    with ProcessPoolExecutor(args.workers) as executor:
        measured = executor.map(partial(measure_clip, args.match_directory, hands), sorted(clips.items()))
        rows = [row for rows in measured for row in rows]
    args.output.write_text(json.dumps(rows), encoding="utf-8")
    print(f"{len(rows)} contacts in {len(clips)} clips; hitting hands {hands}")


if __name__ == "__main__":
    main()
