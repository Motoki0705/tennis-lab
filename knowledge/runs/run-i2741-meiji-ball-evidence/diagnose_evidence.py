"""Verify the published detector store and diagnose its candidates on val."""

from __future__ import annotations

import argparse
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, TypeVar

import numpy as np
import torch
from numpy.typing import NDArray
from replay_evidence import CAMERAS, CHECKPOINT_SHA256, CLIPS, PIPELINE_YAML_SHA256
from select_audit_subset import decode_raw

from src.tennis_scene.evaluation.ball3d.scoring import distribution
from src.tennis_scene.generate_dataset.manifest import ClipManifest
from src.tennis_scene.pipeline.components.ball.ball_detection import BallDetectionOutput
from src.tennis_scene.pipeline.components.ball.ball_evidence import BallHeatmapEvidence
from src.tennis_scene.pipeline.components.ball.ball_points import BallPointsOutput
from src.tennis_scene.pipeline.imports.external_ball_positions import (
    REPORTED_VISIBILITY,
    STATUSES,
    ExternalBallPositions,
    read_external_ball_positions,
)
from src.tennis_scene.pipeline.provenance.artifacts import document_digest
from src.tennis_scene.pipeline.storage.codec import ArtifactCodec
from src.tennis_scene.pipeline.storage.scene_index import read_component_descriptor
from src.utils.checksum import dual_sha256
from src.utils.io import load_json, write_json_atomic

# #2831 / PR #2828, ball3d/loco_scoring.py. Distances are strictly compared.
MATCH_PX = 4.0
GROSS_FHD_PX = (10, 20, 40)
DECODER_ROUNDING_PX = 0.001
SCORE_CUTOFF = 0.5
OutputT = TypeVar("OutputT")


def payload_arrays(value: Any) -> set[str]:
    if isinstance(value, dict):
        if set(value) == {"array"}:
            return {value["array"]}
        return set().union(*(payload_arrays(child) for child in value.values()))
    if isinstance(value, list):
        return set().union(*(payload_arrays(child) for child in value))
    return set()


def load_component(
    store: Path, node: str, pointer: dict[str, Any], source_hash: str,
    codec: ArtifactCodec[OutputT], schema: str, version: int,
) -> tuple[dict[str, Any], OutputT]:
    if (pointer["schema"], pointer["version"]) != (schema, version):
        raise ValueError(f"Unexpected schema for {store.name}/{node}")
    doc = read_component_descriptor(store, pointer, node=node, source_sha256=source_hash)
    if doc["execution_key"] != pointer["execution_key"] or doc["status"] != "complete":
        raise ValueError(f"Incomplete artifact identity for {store.name}/{node}")
    directory = (store / pointer["path"]).parent
    declared_arrays = {directory / name for name in doc["arrays"]}
    if set(directory.glob("*.npy")) != declared_arrays or payload_arrays(doc["payload"]) != set(doc["arrays"]):
        raise ValueError(f"Incomplete array inventory for {store.name}/{node}")
    return doc, codec.load(doc["payload"], directory, doc["arrays"])


def nms_audit(
    evidence: BallHeatmapEvidence, raw_uv: NDArray, raw_score: NDArray, raw_cells: NDArray,
) -> tuple[Counter[str], float, list[dict[str, Any]]]:
    present = evidence.candidate_valid[:, 0]
    nms_cells = evidence.candidate_cells[:, 0]
    nms_score = evidence.candidate_scores[:, 0]
    nms_uv = evidence.candidate_uv_px[:, 0]
    same_cell = present & (raw_cells == nms_cells).all(axis=1)
    same_score = present & (nms_score == raw_score)
    same_uv = present & (raw_uv == nms_uv).all(axis=1)
    uv_error = np.linalg.norm(raw_uv.astype(np.float64) - nms_uv, axis=1)
    reasons = {
        "no_valid_nms": ~present,
        "different_cell_equal_max_score": present & ~same_cell & same_score,
        "different_cell_different_score": present & ~same_cell & ~same_score,
        "same_cell_different_score": same_cell & ~same_score,
        "same_cell_different_uv_beyond_rounding": same_cell & same_score & (uv_error > DECODER_ROUNDING_PX),
    }
    counts = Counter({name: int(mask.sum()) for name, mask in reasons.items()})
    counts.update({
        "camera_frames": len(raw_score),
        "same_native_cell": int(same_cell.sum()),
        "same_score": int(same_score.sum()),
        "same_native_cell_score_uv_exactly": int((same_cell & same_score & same_uv).sum()),
        "same_native_cell_score_uv_within_rounding": int(
            (same_cell & same_score & (uv_error <= DECODER_ROUNDING_PX)).sum(),
        ),
    })
    mismatches = [
        {"frame": int(frame), "reason": reason, "window_start": int(evidence.selected_window_start[frame]),
         "window_time_index": int(evidence.selected_time_index[frame]), "raw_cell": raw_cells[frame],
         "raw_score": raw_score[frame], "raw_uv_px": raw_uv[frame],
         "nms_cell": nms_cells[frame] if present[frame] else None,
         "nms_score": nms_score[frame] if present[frame] else None,
         "nms_uv_px": nms_uv[frame] if present[frame] else None}
        for reason, mask in reasons.items() for frame in np.flatnonzero(mask)
    ]
    return counts, float(uv_error[same_cell].max(initial=0.0)), mismatches


def candidate_distances(
    reference_xy: NDArray, raw_cells: NDArray, evidence: BallHeatmapEvidence,
) -> tuple[NDArray, NDArray]:
    """Nearest of the up to seven peaks that can accompany the raw argmax."""
    cells = evidence.candidate_cells
    available = evidence.candidate_valid
    # Saved NMS slots are sorted by score. Use only distinct native cells and
    # reserve slot zero for the exact raw argmax, as in the frozen draw.
    flat_cells = np.where(available, cells[..., 1] * evidence.heatmaps.shape[-1] + cells[..., 0], -1)
    ordered = np.sort(flat_cells, axis=1)
    if np.any((ordered[:, 1:] >= 0) & (ordered[:, 1:] == ordered[:, :-1])):
        raise ValueError("NMS contains duplicate native cells")
    other = available & (cells != raw_cells[:, None, :]).any(axis=-1)
    added = other & (np.cumsum(other, axis=1) <= 7)
    errors = np.linalg.norm(evidence.candidate_uv_px.astype(np.float64) - reference_xy[:, None, :], axis=-1)
    return (
        np.min(errors, axis=1, where=added, initial=np.inf),
        np.min(errors, axis=1, where=added & (evidence.candidate_scores >= SCORE_CUTOFF), initial=np.inf),
    )


def candidate_hits(
    reference_xy: NDArray, raw_cells: NDArray, evidence: BallHeatmapEvidence,
) -> tuple[NDArray, NDArray]:
    before, after = candidate_distances(reference_xy, raw_cells, evidence)
    return before < MATCH_PX, after < MATCH_PX


def reference_masks(reference: ExternalBallPositions, index: int) -> dict[str, NDArray]:
    usable = reference.usable[index]
    masks = {status: usable & (reference.status[index] == code) for code, status in enumerate(STATUSES)}
    masks["observed"] &= reference.reported_visibility[index] == REPORTED_VISIBILITY.index("visible")
    return {**masks, "approved_all": usable}


def rate(mask: NDArray, eligible: NDArray) -> dict[str, int | float | None]:
    hits, total = int((mask & eligible).sum()), int(eligible.sum())
    return {"hits": hits, "eligible": total, "rate": hits / total if total else None}


def distances(values: NDArray) -> dict[str, Any]:
    return {**distribution(values), "p95": float(np.percentile(values, 95)) if len(values) else None}


def candidate_rates(
    known: NDArray, raw_valid: NDArray, raw_near: NDArray, other_before: NDArray, other_after: NDArray,
) -> dict[str, Any]:
    top1_after = raw_valid & raw_near
    top8_before = raw_near | other_before
    top8_after = top1_after | other_after
    wrong = known & raw_valid & ~raw_near
    return {
        "top1_before": rate(raw_near, known), "top1_after": rate(top1_after, known),
        "top8_before": rate(top8_before, known), "top8_after": rate(top8_after, known),
        "no_correct_top8_before": rate(~top8_before, known),
        "no_correct_top8_after": rate(~top8_after, known),
        "raw_wrong_top8_before": rate(top8_before, wrong), "raw_wrong_top8_after": rate(top8_after, wrong),
        "raw_wrong_no_correct_top8_before": rate(~top8_before, wrong),
        "raw_wrong_no_correct_top8_after": rate(~top8_after, wrong),
    }


def summarize_val(frames: dict[str, NDArray], known: NDArray) -> dict[str, Any]:
    raw_valid, gated, accepted = (frames[name] for name in ("raw_valid", "gated", "accepted"))
    raw_error, after_error = frames["raw_error"], frames["after_error"]
    top1_before = raw_error < MATCH_PX
    top1_after = raw_valid & top1_before
    top8_after = top1_after | frames["other_after"]
    wrong = known & raw_valid & ~top1_before
    correct = known & top1_after
    gross = {
        str(threshold): {
            name: rate(error > threshold * frames["scale"], known & selected)
            for name, error, selected in (("raw", raw_error, raw_valid), ("current_before_loess", raw_error, accepted),
                                          ("current_after_loess", after_error, accepted))
        }
        for threshold in GROSS_FHD_PX
    }
    return {
        **candidate_rates(known, raw_valid, top1_before, frames["other_before"], frames["other_after"]),
        "raw_gross_20_top8_after": rate(top8_after, known & raw_valid & (raw_error > 20 * frames["scale"])),
        "false_rejected_current": rate(~accepted, correct),
        "false_rejected_linear_gate": rate(~gated, correct),
        "false_rejected_consensus_after_linear_gate": rate(gated & ~accepted, correct),
        "loess_at_accepted": distances(frames["loess_shift"][known & accepted]),
        "loess_at_accepted_raw_correct": distances(frames["loess_shift"][correct & accepted]),
        "loess_correct_to_wrong": rate(after_error >= MATCH_PX, correct & accepted),
        "loess_wrong_to_correct": rate(after_error < MATCH_PX, wrong & accepted),
        "gross_error": gross,
    }


def inspect_store(input_path: Path, root: Path, progress_path: Path, output: Path) -> None:
    frozen_path = root / "replay-inputs.json"
    audit, frozen, progress = (load_json(path) for path in (input_path, frozen_path, progress_path))
    config = frozen["config"]
    detector = config["ball_detection"]
    checkpoint = config["checkpoint"]
    if (config["pipeline_yaml_sha256"] != PIPELINE_YAML_SHA256 or checkpoint["sha256"] != CHECKPOINT_SHA256
            or dual_sha256(checkpoint["path"]) != CHECKPOINT_SHA256
            or (detector["score_threshold"], detector["subpixel_refine"]) != (SCORE_CUTOFF, True)
            or dual_sha256(audit["dataset"]["path"]) != audit["dataset"]["sha256"]
            or audit["dataset"]["sha256"] != frozen["dataset_sha256"]
            or frozen["dataset_id"] != "meiji_4cam"):
        raise ValueError("Replay and audit must use the same pinned media and detector")
    clips = audit["clips"]
    if (set(clips) != set(frozen["clips"]) or set(clips) != set(progress["clips"])
            or set(clips) != set(CLIPS)
            or Counter(row["split"] for row in clips.values()) != {"train": 47, "val": 11, "test": 11}):
        raise ValueError("Replay must have all 69 clips on the fixed 47/11/11 split")
    names = {f"{node}/{camera}" for node in ("ball_detection", "ball_points") for camera in CAMERAS}
    inventories = {}
    states: Counter[str] = Counter()
    nms: dict[str, Counter[str]] = defaultdict(Counter)
    mismatch_rows: list[dict[str, Any]] = []
    nms_uv_max_px = detector_uv_max_px = 0.0
    val: dict[str, list[NDArray]] = defaultdict(list)
    node_seconds: dict[str, float] = defaultdict(float)
    det_codec = ArtifactCodec[BallDetectionOutput](BallDetectionOutput)
    pts_codec = ArtifactCodec[BallPointsOutput](BallPointsOutput)
    for clip_id in sorted(clips):
        row = clips[clip_id]
        split, size, count = row["split"], tuple(row["size_wh"]), row["frames"]
        store = root / "store" / clip_id
        index = load_json(store / "scene.json")
        source = frozen["clips"][clip_id]["source"]
        source_hash = document_digest(source)
        published = progress["clips"][clip_id]
        pointers = index["artifacts"]
        pin = row["clip_manifest"]
        if (index["source"] != source or index["source_sha256"] != source_hash or source["clip_id"] != clip_id
                or set(pointers) != names or set(published) != names
                or any(pointers[node] != published[node]["reference"] for node in names)
                or not pin["sha256"] == frozen["clips"][clip_id]["clip_json_sha256"] == dual_sha256(pin["path"])
                or tuple(video["camera_id"] for video in source["videos"]) != CAMERAS):
            raise ValueError(f"Replay source or publication mismatch: {clip_id}")
        states.update(item["status"] for item in published.values())
        for node, item in published.items():
            node_seconds[node.split("/")[0]] += item["seconds"] or 0.0
        reference = None
        if split == "val":
            ref_pin = row["external_2d_reference"]
            reference = read_external_ball_positions(Path(ref_pin["path"]), ClipManifest.load(Path(pin["path"]).parent))
            if reference.sha256 != ref_pin["sha256"] or reference.camera_ids != CAMERAS:
                raise ValueError(f"External reference mismatch: {clip_id}")
        artifact_rows = {}
        for camera_index, video in enumerate(source["videos"]):
            camera = video["camera_id"]
            if ((video["width"], video["height"]) != size or (video["num_frames"], video["fps"]) != (count, row["fps"])
                    or video["sha256"] != row["media"][camera]["sha256"]):
                raise ValueError(f"Replay camera axis mismatch: {clip_id}/{camera}")
            det_node, pts_node = f"ball_detection/{camera}", f"ball_points/{camera}"
            detection: BallDetectionOutput
            points: BallPointsOutput
            det_doc, detection = load_component(store, det_node, pointers[det_node], source_hash,
                                                det_codec, "ball_detections", 2)
            pts_doc, points = load_component(store, pts_node, pointers[pts_node], source_hash,
                                             pts_codec, "ball_points", 4)
            evidence = detection.evidence
            if (evidence is None or evidence.source_size_wh != size or points.source_size_wh != size
                    or detection.camera_id != camera or points.camera_id != camera
                    or len(detection.frame_indices) != count or len(points.frame_indices) != count
                    or evidence.config.max_candidates != 8
                    or det_doc["dependencies"] or pts_doc["dependencies"] != {"detections": pointers[det_node]}
                    or det_doc["identity"]["settings"]["checkpoint"] != checkpoint
                    or det_doc["identity"]["settings"]["config"] != detector
                    or pts_doc["identity"]["settings"]["smoothing"] != config["ball_smoothing"]
                    or any(doc["identity"]["implementation"] != config["implementation"] for doc in (det_doc, pts_doc))
                    or not np.array_equal(detection.observed, points.smoothing.source_observed)
                    or not np.array_equal(detection.confidence[points.observed], points.confidence[points.observed])):
                raise ValueError(f"Replay component input/time axis mismatch: {clip_id}/{camera}")
            for node, doc in ((det_node, det_doc), (pts_node, pts_doc)):
                artifact_rows[node] = {"reference": pointers[node], "arrays": doc["arrays"]}
            raw_uv, raw_score, raw_cells = decode_raw(evidence.heatmaps, size, True)
            raw_valid = raw_score >= SCORE_CUTOFF
            kept = detection.observed
            uv_error = np.linalg.norm(detection.uv_px[kept].astype(np.float64) - raw_uv[kept], axis=1)
            detector_uv_max_px = max(detector_uv_max_px, float(uv_error.max(initial=0.0)))
            if detector_uv_max_px > DECODER_ROUNDING_PX or np.any(kept & ~raw_valid) or not np.array_equal(
                raw_score[kept], detection.confidence[kept],
            ):
                raise ValueError(f"Raw decoder disagrees with gated detector output: {clip_id}/{camera}")
            counts, max_uv, mismatch = nms_audit(evidence, raw_uv, raw_score, raw_cells)
            nms[split].update(counts)
            nms_uv_max_px = max(nms_uv_max_px, max_uv)
            mismatch_rows.extend({"clip_id": clip_id, "camera": camera, **record} for record in mismatch)

            if reference is not None:
                ref_xy = reference.uv_px[camera_index]
                other_before, other_after = candidate_hits(ref_xy, raw_cells, evidence)
                cols = {
                    "raw_valid": raw_valid, "gated": kept, "accepted": points.observed,
                    "raw_error": np.linalg.norm(raw_uv - ref_xy, axis=1),
                    "after_error": np.linalg.norm(points.uv_px - ref_xy, axis=1),
                    "loess_shift": np.linalg.norm(points.uv_px.astype(np.float64) - detection.uv_px, axis=1),
                    "other_before": other_before, "other_after": other_after,
                    "scale": np.full(count, math.hypot(*size) / math.hypot(1920, 1080)),
                    **reference_masks(reference, camera_index),
                }
                for key, values in cols.items():
                    val[key].append(values)
        inventories[clip_id] = {"split": split, "frames_per_camera": count, "source_sha256": source_hash,
                                "scene_index_sha256": dual_sha256(store / "scene.json"), "components": artifact_rows}
        print(f"Verified {clip_id} ({len(inventories)}/{len(clips)})", flush=True)

    combined = {key: np.concatenate(values) for key, values in val.items()}
    nms_total: Counter[str] = Counter()
    for counts in nms.values():
        nms_total.update(counts)
    output.mkdir(parents=True, exist_ok=False)
    write_json_atomic(output / "evidence-manifest.json", {
        "schema": "meiji4_ball_evidence_audit.v1", "config": config,
        "input_manifest_sha256": dual_sha256(input_path), "replay_inputs_sha256": dual_sha256(frozen_path),
        "progress_sha256": dual_sha256(progress_path), "replay_head": progress["git_head"],
        "replay_status": progress["status"], "replay_error": progress.get("error"),
        "clip_count": len(inventories), "camera_count": len(CAMERAS), "component_states": dict(states),
        "camera_frames": nms_total["camera_frames"], "node_wall_seconds_sum": dict(node_seconds),
        "clips": inventories,
    })
    write_json_atomic(output / "nms-first.json", {
        "counts": dict(nms_total), "by_split": nms, "decoder_rounding_px": DECODER_ROUNDING_PX,
        "max_nms_first_distance_same_cell_px": nms_uv_max_px,
        "max_redecoded_distance_from_gated_detector_px": detector_uv_max_px,
        "mismatches": mismatch_rows,
    })
    write_json_atomic(output / "val-candidate-diagnostics.json", {
        "camera_frames": len(combined["raw_valid"]), "match_px_strict_below": MATCH_PX,
        "score_cutoff_inclusive": SCORE_CUTOFF, "gross_thresholds_fhd_px_strict_above": GROSS_FHD_PX,
        "loess_all_current_accepted": distances(combined["loess_shift"][combined["accepted"]]),
        "external_reference_strata": {name: summarize_val(combined, combined[name]) for name in (*STATUSES, "approved_all")},
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-manifest", type=Path, required=True)
    parser.add_argument("--evidence-root", type=Path, required=True)
    parser.add_argument("--progress", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    inspect_store(args.input_manifest, args.evidence_root.resolve(strict=True), args.progress, args.output)


if __name__ == "__main__":
    main()
