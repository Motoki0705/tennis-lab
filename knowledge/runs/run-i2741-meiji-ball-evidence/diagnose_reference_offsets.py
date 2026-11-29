"""Measure val reference offsets, candidate sensitivity, and frozen audit mark origins."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from diagnose_evidence import (
    SCORE_CUTOFF,
    candidate_distances,
    candidate_rates,
    distances,
    load_component,
    rate,
    reference_masks,
)
from numpy.typing import NDArray
from publish_audit_reference import LETTERS
from replay_evidence import CAMERAS
from select_audit_subset import decode_raw

from src.tennis_scene.generate_dataset.manifest import ClipManifest
from src.tennis_scene.pipeline.components.ball.ball_detection import BallDetectionOutput
from src.tennis_scene.pipeline.imports.external_ball_positions import (
    STATUSES,
    read_external_ball_positions,
)
from src.tennis_scene.pipeline.storage.codec import ArtifactCodec
from src.utils.checksum import dual_sha256
from src.utils.io import load_json, write_json_atomic

RUN = Path(__file__).resolve().parent
FHD = (1920, 1080)
MATCH_WIDTHS_FHD_PX = (4, 10, 20)
EVIDENCE_MANIFEST_SHA256 = "3e52a9d059ff633dc1db49b96e5a5f58494b7618f83d9e51eb15fac916c9b25d"
SHIFTS = ("-2", "-1", "-0.5", "0", "+0.5", "+1", "+2")
SPEED_EDGES = (0, 3, 8, 15, 100, math.inf)


def candidate_sensitivity(frames: dict[str, NDArray], known: NDArray) -> dict[str, dict[str, Any]]:
    result = {}
    for width in MATCH_WIDTHS_FHD_PX:
        limit = width * frames["scale"]
        result[str(width)] = candidate_rates(
            known, frames["raw_valid"], frames["raw_error"] < limit,
            frames["other_before"] < limit, frames["other_after"] < limit,
        )
    return result


def temporal_residuals(
    reference: NDArray, detection: NDArray, known: NDArray, detected: NDArray,
) -> dict[str, NDArray]:
    """Compare r[t] to d[t + shift] within one camera timeline."""
    paired = known & detected
    centers = np.flatnonzero(paired[:-2] & paired[1:-1] & paired[2:]) + 1
    centers = centers[(centers >= 2) & (centers < len(paired) - 2)]
    target = reference[centers].astype(np.float64)
    detection = detection.astype(np.float64)
    here = detection[centers]
    result = {
        "residual": target - here,
        "velocity": (detection[centers + 1] - detection[centers - 1]) / 2,
        "0": np.linalg.norm(here - target, axis=1),
    }
    for shift in (-2, -1, 1, 2):
        neighbor = centers + shift
        shifted = detection[neighbor]
        result[f"{shift:+d}"] = np.where(detected[neighbor], np.linalg.norm(shifted - target, axis=1), np.nan)
        if abs(shift) == 1:
            result[f"{shift / 2:+g}"] = np.linalg.norm((here + shifted) / 2 - target, axis=1)
    return result


def quantiles(values: NDArray) -> dict[str, int | float | None]:
    if not len(values):
        return dict.fromkeys(("p10", "p25", "median", "p75", "p90", "iqr")) | {"count": 0}
    percentiles = np.asarray(np.percentile(values, (10, 25, 50, 75, 90)))
    p10, p25, median, p75, p90 = (float(value) for value in percentiles)
    return {"count": len(values), "p10": p10, "p25": p25, "median": median, "p75": p75, "p90": p90, "iqr": p75 - p25}


def distance_summary(values: NDArray) -> dict[str, Any]:
    present = np.isfinite(values)
    return {
        **quantiles(values[present]),
        "under_4_px": rate(values < 4, present),
        "under_10_px": rate(values < 10, present),
        "over_20_px": rate(values > 20, present),
    }


def summarize_alignment(frames: dict[str, NDArray]) -> dict[str, Any]:
    error = frames["0"]
    velocity, residual = frames["velocity"], frames["residual"]
    speed = np.linalg.norm(velocity, axis=1)
    moving = (speed > 3) & (error < 40)
    dx, dy = residual[moving].T
    vx, vy = velocity[moving].T
    along = (dx * vx + dy * vy) / speed[moving] ** 2
    perpendicular = np.abs(dx * vy - dy * vx) / speed[moving]
    close = error < 20
    by_camera = {}
    for camera in CAMERAS:
        view = frames["camera"] == camera
        by_camera[camera] = {
            "same_frame_distance_px": distance_summary(error[view]),
            "dx_px_at_distance_under_20": quantiles(residual[view & close, 0]),
            "dy_px_at_distance_under_20": quantiles(residual[view & close, 1]),
        }
    return {
        "center_frames": len(error),
        "distance_px_by_shift_frames": {shift: distance_summary(frames[shift]) for shift in SHIFTS},
        "same_frame_distance_px_by_speed_px_per_frame": {
            f"[{lo:g},{hi:g})": distance_summary(error[(speed >= lo) & (speed < hi)])
            for lo, hi in zip(SPEED_EDGES[:-1], SPEED_EDGES[1:], strict=True)
        },
        "velocity_projection_at_speed_over_3_and_distance_under_40": {
            "along_velocity_frames": quantiles(along),
            "perpendicular_distance_px": quantiles(perpendicular),
        },
        "by_camera": by_camera,
    }


def audit_mark_origins(root: Path, input_sha256: str) -> dict[str, Any]:
    manifest = load_json(RUN / "audit-reference" / "audit-reference-manifest.json")
    key_path = root / "visual-subset" / "private-key.json"
    journal_path = RUN / "audit-decisions.jsonl"
    if (dual_sha256(key_path) != manifest["private_key_sha256"]
            or dual_sha256(journal_path) != manifest["blind_decisions_sha256"]):
        raise ValueError("Audit key or frozen journal fingerprint mismatch")
    key = load_json(key_path)
    answers = [json.loads(line) for line in journal_path.read_text(encoding="utf-8").splitlines()]
    decisions = {row["case_id"]: row["answer"] for row in answers}
    cases = {row["case_id"]: row for row in key["cases"]}
    if (not key["input_manifest_sha256"] == manifest["input_manifest_sha256"] == input_sha256
            or len(answers) != len(decisions) or len(key["cases"]) != len(cases)
            or cases.keys() != decisions.keys()
            or Counter(row["split"] for row in cases.values()) != {"val": 300, "test": 300}):
        raise ValueError("The frozen audit journal must match both 300-case splits")

    counts: dict[str, Counter[str]] = {"val": Counter(), "test": Counter()}
    reference_distances = []
    for case_id, case in cases.items():
        answer = decisions[case_id]
        if answer not in LETTERS:
            continue
        chosen = [mark for mark in case["marks"] if mark["label"] == answer]
        if len(chosen) != 1:
            raise ValueError(f"Missing or ambiguous audit mark: {case_id}")
        mark = chosen[0]
        origins = {"other_local_peak" if name.startswith("raw_local_peak_") else name for name in mark["origins"]}
        if not origins or origins - {"other_local_peak", "external_2d_reference", "raw_argmax"}:
            raise ValueError(f"Unexpected mark origin: {case_id}")
        counts[case["split"]]["+".join(sorted(origins))] += 1
        if "external_2d_reference" in origins:
            argmax = [other["xy_px"] for other in case["marks"] if "raw_argmax" in other["origins"]]
            if len(argmax) != 1:
                raise ValueError(f"Expected a single argmax mark: {case_id}")
            reference_distances.append(np.linalg.norm(np.array(mark["xy_px"]) - argmax[0]))
    if any(sum(counts[split].values()) != manifest["answers_by_split"][split]["mark"] for split in counts):
        raise ValueError("Chosen-mark counts disagree with the published audit")
    return {
        "by_split": counts,
        "total": counts["val"] + counts["test"],
        "argmax_distance_at_external_reference_mark_choice_px": distances(np.array(reference_distances)),
        "private_key_sha256": manifest["private_key_sha256"],
        "blind_decisions_sha256": manifest["blind_decisions_sha256"],
    }


def diagnose(root: Path, output: Path) -> None:
    evidence_path = root / "verified-evidence" / "evidence-manifest.json"
    inputs_path = RUN / "input-manifest.json"
    if dual_sha256(evidence_path) != EVIDENCE_MANIFEST_SHA256:
        raise ValueError("Expected the previously verified detector evidence manifest")
    evidence_manifest = load_json(evidence_path)
    inputs_sha256 = dual_sha256(inputs_path)
    if (inputs_sha256 != evidence_manifest["input_manifest_sha256"]
            or dual_sha256(RUN / "replay-inputs.json") != evidence_manifest["replay_inputs_sha256"]):
        raise ValueError("Verified evidence must correspond to the bundled inputs")
    config = evidence_manifest["config"]["ball_detection"]
    if (config["score_threshold"], config["subpixel_refine"]) != (SCORE_CUTOFF, True):
        raise ValueError("Candidate decoder must use the pinned score and subpixel settings")
    inputs = load_json(inputs_path)
    codec = ArtifactCodec[BallDetectionOutput](BallDetectionOutput)
    candidate_columns: dict[str, list[NDArray]] = defaultdict(list)
    temporal_columns: dict[str, list[NDArray]] = defaultdict(list)
    for clip_id in inputs["splits"]["val"]:
        row = inputs["clips"][clip_id]
        published = evidence_manifest["clips"][clip_id]
        width, height = row["size_wh"]
        size, count = (width, height), row["frames"]
        clip_pin, ref_pin = row["clip_manifest"], row["external_2d_reference"]
        if ((published["split"], published["frames_per_camera"]) != ("val", count)
                or dual_sha256(clip_pin["path"]) != clip_pin["sha256"]):
            raise ValueError(f"Clip manifest or timeline mismatch: {clip_id}")
        clip = ClipManifest.load(Path(clip_pin["path"]).parent)
        reference = read_external_ball_positions(Path(ref_pin["path"]), clip)
        if reference.sha256 != ref_pin["sha256"] or reference.camera_ids != CAMERAS:
            raise ValueError(f"External reference mismatch: {clip_id}")
        for camera_index, camera in enumerate(CAMERAS):
            node = f"ball_detection/{camera}"
            item = published["components"][node]
            detection: BallDetectionOutput
            descriptor, detection = load_component(
                root / "store" / clip_id, node, item["reference"], published["source_sha256"],
                codec, "ball_detections", 2,
            )
            evidence = detection.evidence
            if (evidence is None or evidence.source_size_wh != size or evidence.config.max_candidates != 8
                    or detection.camera_id != camera or len(detection.frame_indices) != count
                    or descriptor["arrays"] != item["arrays"]):
                raise ValueError(f"Verified detection does not match the camera axis: {clip_id}/{camera}")
            ref_xy = reference.uv_px[camera_index]
            masks = reference_masks(reference, camera_index)
            raw_xy, score, cells = decode_raw(evidence.heatmaps, size, True)
            other_before, other_after = candidate_distances(ref_xy, cells, evidence)
            for name, values in {
                "scale": np.full(count, math.hypot(*size) / math.hypot(*FHD)),
                "raw_valid": score >= SCORE_CUTOFF,
                "raw_error": np.linalg.norm(raw_xy - ref_xy, axis=1),
                "other_before": other_before, "other_after": other_after,
                **masks,
            }.items():
                candidate_columns[name].append(values)
            temporal = temporal_residuals(ref_xy, detection.uv_px, masks["observed"], detection.observed)
            for name, values in (temporal | {"camera": np.full(len(temporal["0"]), camera)}).items():
                temporal_columns[name].append(values)
        print(f"Verified and analyzed {clip_id}", flush=True)

    candidates = {name: np.concatenate(arrays) for name, arrays in candidate_columns.items()}
    alignment = {name: np.concatenate(arrays) for name, arrays in temporal_columns.items()}
    sensitivity = {name: candidate_sensitivity(candidates, candidates[name]) for name in (*STATUSES, "approved_all")}
    legacy = load_json(RUN / "val-candidate-diagnostics.json")
    if (len(candidates["raw_valid"]) != legacy["camera_frames"] or not np.all(candidates["scale"] == 1)
            or any(rates["4"] != {key: legacy["external_reference_strata"][name][key] for key in rates["4"]}
                   for name, rates in sensitivity.items())):
        raise ValueError("FHD 4 px sensitivity must reproduce the published source-pixel candidate results on this dataset")
    write_json_atomic(output, {
        "evidence_manifest_sha256": EVIDENCE_MANIFEST_SHA256,
        "input_manifest_sha256": inputs_sha256,
        "replay_inputs_sha256": evidence_manifest["replay_inputs_sha256"],
        "legacy_candidate_diagnostics_sha256": dual_sha256(RUN / "val-candidate-diagnostics.json"),
        "candidate_sensitivity": {
            "camera_frames": len(candidates["raw_valid"]),
            "score_cutoff_inclusive": SCORE_CUTOFF,
            "match_fhd_px_strict_below": MATCH_WIDTHS_FHD_PX,
            "external_reference_strata_by_match_fhd_px": sensitivity,
        },
        "temporal_alignment": summarize_alignment(alignment),
        "audit_mark_origins": audit_mark_origins(root, inputs_sha256),
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    diagnose(args.evidence_root.resolve(strict=True), args.output)


if __name__ == "__main__":
    main()
