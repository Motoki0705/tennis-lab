"""Select the preregistered blind Meiji-4cam audit cases from shared inputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any, TypeAlias

import numpy as np
import torch

from src.tennis_scene.generate_dataset.manifest import ClipManifest
from src.tennis_scene.pipeline.imports.external_ball_positions import (
    STATUSES,
    read_external_ball_positions,
)
from src.tennis_scene.pipeline.provenance.artifacts import document_digest
from src.tennis_scene.pipeline.storage.codec import unpack_value
from src.tennis_scene.pipeline.storage.scene_index import read_component_descriptor
from src.utils.checksum import dual_sha256
from src.utils.data.heatmaps import heatmaps_to_argmax, refine_peaks_log_parabolic
from src.utils.geometry.keypoints import denormalize_grid_keypoints
from src.utils.io import load_json, write_json_atomic

SEED = 42
QUOTA = 75
EVENT_KINDS = ("shot", "bounce", "net")
CAMERAS = ("cam0", "cam1", "cam2", "cam3")
FHD_ERROR_PX = 20.0
FrameKey: TypeAlias = tuple[str, str, int]
ViewArrays: TypeAlias = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]


def rank(*fields: object) -> str:
    raw = json.dumps([SEED, *fields], ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("ascii")).hexdigest()


def draw(split: str, memberships: Mapping[FrameKey, tuple[str, ...]]) -> tuple[dict[FrameKey, str], dict[str, int]]:
    """Give each case an assignment and retain eligibility in the private output."""
    selected: dict[FrameKey, str] = {}

    def take(pool: str, count: int, eligible: list[FrameKey]) -> None:
        unused = (key for key in eligible if key not in selected)
        for key in sorted(unused, key=lambda key: (rank(split, pool, *key), key))[:count]:
            selected[key] = pool

    pools = {tag: [key for key, tags in memberships.items() if tag in tags]
             for tag in (*EVENT_KINDS, "event", "raw_disagreement", "uncertain_reference")}
    all_frames = list(memberships)
    take("uniform", QUOTA, all_frames)
    for kind in EVENT_KINDS:
        take(kind, QUOTA // 3, pools[kind])
    event_count = len(selected) - min(QUOTA, len(all_frames))
    take("event_fill", QUOTA - event_count, pools["event"])
    take("raw_disagreement", QUOTA, pools["raw_disagreement"])
    take("uncertain_reference", QUOTA, pools["uncertain_reference"])
    take("uniform_fill", 4 * QUOTA - len(selected), all_frames)
    return selected, {key: len(values) for key, values in pools.items()} | {"uniform": len(all_frames)}


def decode_raw(heatmaps: np.ndarray, size: tuple[int, int], subpixel: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    all_coords, all_scores, all_cells = [], [], []
    height, width = heatmaps.shape[1:]
    for start in range(0, len(heatmaps), 32):
        batch = torch.from_numpy(np.array(heatmaps[start:start + 32], copy=True))
        normalized, score = heatmaps_to_argmax(batch)
        cells = np.rint(normalized.numpy() * [width - 1, height - 1]).astype(np.int64)
        if subpixel:
            normalized = refine_peaks_log_parabolic(batch, normalized)
        all_coords.append(denormalize_grid_keypoints(normalized.numpy(), *size))
        all_scores.append(score.numpy())
        all_cells.append(cells)
    return np.concatenate(all_coords), np.concatenate(all_scores), np.concatenate(all_cells)


def private_marks(
    case_id: str, raw: np.ndarray, raw_cell: np.ndarray, peaks: np.ndarray,
    cells: np.ndarray, valid: np.ndarray, reference: np.ndarray | None,
) -> list[dict[str, Any]]:
    marks: dict[tuple[float, ...], list[str]] = {tuple(raw.tolist()): ["raw_argmax"]}
    used_cells = {tuple(raw_cell.tolist())}
    for index, (point, cell, enabled) in enumerate(zip(peaks, cells, valid, strict=True)):
        cell_key = tuple(cell.tolist())
        if not enabled or cell_key in used_cells:
            continue
        used_cells.add(cell_key)
        marks.setdefault(tuple(point.tolist()), []).append(f"raw_local_peak_{index}")
        if len(used_cells) == 8:
            break
    if reference is not None:
        marks.setdefault(tuple(reference.tolist()), []).append("external_2d_reference")
    return [{"label": chr(ord("A") + index), "xy_px": xy, "origins": marks[xy]}
            for index, xy in enumerate(sorted(marks, key=lambda point: (rank("mark", case_id, point), point)))]


def event_windows(events: list[dict[str, Any]], count: int) -> list[tuple[str, ...]]:
    windows: list[set[str]] = [set() for _ in range(count)]
    for event in events:
        kind, center = event["kind"], event["frame"]
        if type(center) is not int or not 0 <= center < count:
            raise ValueError("Event labels must use the original zero-based frame axis.")
        if kind in EVENT_KINDS:
            for frame in range(max(0, center - 3), min(count, center + 4)):
                windows[frame].add(kind)
    return [(*sorted(kinds), "event") if kinds else () for kinds in windows]


def memberships_for_view(
    event_tags: list[tuple[str, ...]], reference: np.ndarray, usable: np.ndarray,
    status: np.ndarray, raw: np.ndarray, raw_valid: np.ndarray, size: tuple[int, int],
) -> list[tuple[str, ...]]:
    error = np.linalg.norm(raw - reference, axis=1)
    threshold_px = FHD_ERROR_PX * math.hypot(*size) / math.hypot(1920, 1080)
    disagreement = usable & ((raw_valid & (error > threshold_px))
                             | (~raw_valid & (status == STATUSES.index("observed"))))
    uncertain = np.isin(status, [STATUSES.index("estimated"), STATUSES.index("candidate_supported")])
    return [
        (*tags, *(("raw_disagreement",) if disagrees else ()), *(("uncertain_reference",) if uncertain_ref else ()))
        for tags, disagrees, uncertain_ref in zip(event_tags, disagreement, uncertain, strict=True)
    ]


def read_clip(
    clip_id: str, row: dict[str, Any], frozen: dict[str, Any], evidence_root: Path,
    score_threshold: float, subpixel: bool,
) -> tuple[dict[FrameKey, tuple[str, ...]], dict[tuple[str, str], ViewArrays], dict[str, str]]:
    clip_pin = row["clip_manifest"]
    clip_path = Path(clip_pin["path"])
    clip = ClipManifest.load(clip_path.parent)
    if clip.clip_id != clip_id or dual_sha256(clip_path) != clip_pin["sha256"]:
        raise ValueError(f"Clip manifest changed: {clip_id}.")
    ref_pin = row["external_2d_reference"]
    reference = read_external_ball_positions(Path(ref_pin["path"]), clip)
    if reference.sha256 != ref_pin["sha256"]:
        raise ValueError(f"External 2D reference changed: {clip_id}.")
    event_pin = row["event_annotation"]
    event_bytes = Path(event_pin["path"]).read_bytes()
    if hashlib.sha256(event_bytes).hexdigest() != event_pin["sha256"]:
        raise ValueError(f"Event annotations changed: {clip_id}.")
    events = json.loads(event_bytes)
    size = clip.width, clip.height
    if (events["clip_id"], events["frames"], events["fps"]) != (clip_id, clip.num_frames, clip.fps):
        raise ValueError(f"Event annotation timeline differs from the clip: {clip_id}.")
    tags = event_windows(events["events"], clip.num_frames)

    store = evidence_root / "store" / clip_id
    scene_index = load_json(store / "scene.json")
    source = frozen["source"]
    source_hash = document_digest(source)
    if (scene_index["source_sha256"] != source_hash or scene_index["source"] != source
            or frozen["clip_json_sha256"] != clip_pin["sha256"]):
        raise ValueError(f"Detector store source differs from the audit dataset: {clip_id}.")
    expected_media_hashes = {camera: row["media"][camera]["sha256"] for camera in CAMERAS}
    if {video["camera_id"]: video["sha256"] for video in source["videos"]} != expected_media_hashes:
        raise ValueError(f"Detector media differs from the audit dataset: {clip_id}.")
    memberships: dict[FrameKey, tuple[str, ...]] = {}
    marks_by_view: dict[tuple[str, str], ViewArrays] = {}
    artifact_hashes: dict[str, str] = {}
    usable = reference.usable
    for camera_index, camera in enumerate(CAMERAS):
        node = f"ball_detection/{camera}"
        pointer = scene_index["artifacts"][node]
        if (pointer["schema"], pointer["version"]) != ("ball_detections", 2):
            raise ValueError(f"Expected the fixed model evidence contract: {clip_id}/{camera}.")
        descriptor = read_component_descriptor(store, pointer, node=node, source_sha256=source_hash)
        directory = (store / pointer["path"]).parent
        evidence = descriptor["payload"]["evidence"]
        if (descriptor["payload"]["camera_id"] != camera or tuple(evidence["source_size_wh"]) != size
                or evidence["config"]["max_candidates"] != 8):
            raise ValueError(f"Detector evidence source or candidate count differs: {clip_id}/{camera}.")
        # These are the only artifact arrays read. Gated coordinates and ball_points
        # never enter the draw or sheet, even if those artifacts already exist.
        arrays = unpack_value({name: evidence[name] for name in (
            "heatmaps", "candidate_uv_px", "candidate_cells", "candidate_valid",
        )}, directory, descriptor["arrays"])
        if (len(arrays["heatmaps"]) != clip.num_frames or arrays["candidate_uv_px"].shape != (clip.num_frames, 8, 2)
                or arrays["candidate_cells"].shape != (clip.num_frames, 8, 2)
                or arrays["candidate_valid"].shape != (clip.num_frames, 8)):
            raise ValueError(f"Incomplete detector frame or candidate axis: {clip_id}/{camera}.")
        raw, scores, raw_cells = decode_raw(arrays["heatmaps"], size, subpixel)
        each_ref = reference.uv_px[camera_index]
        each_usable = usable[camera_index]
        view_tags = memberships_for_view(tags, each_ref, each_usable, reference.status[camera_index],
                                          raw, scores >= score_threshold, size)
        memberships.update({(clip_id, camera, frame): labels for frame, labels in enumerate(view_tags)})
        marks_by_view[clip_id, camera] = (raw, raw_cells, arrays["candidate_uv_px"], arrays["candidate_cells"],
                                           arrays["candidate_valid"], each_ref, each_usable)
        artifact_hashes[camera] = pointer["sha256"]
    return memberships, marks_by_view, artifact_hashes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-manifest", required=True, type=Path)
    parser.add_argument("--evidence-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    manifest_bytes = args.input_manifest.read_bytes()
    manifest = json.loads(manifest_bytes)
    root = args.evidence_root.resolve(strict=True)
    frozen = load_json(root / "replay-inputs.json")
    if manifest["dataset"]["sha256"] != frozen["dataset_sha256"]:
        raise ValueError("Audit manifest and detector replay use different datasets.")
    ball = frozen["config"]["ball_detection"]
    if (ball["score_threshold"], ball["subpixel_refine"]) != (0.5, True):
        raise ValueError("Expected the preregistered raw score threshold and subpixel decode.")
    private_rows: list[dict[str, Any]] = []
    review_rows: list[dict[str, Any]] = []
    counts, evidence_hashes = {}, {}
    for split in ("val", "test"):
        clip_ids = sorted(clip_id for clip_id, clip in manifest["clips"].items() if clip["split"] == split)
        if len(clip_ids) != 11:
            raise ValueError(f"Expected the frozen 11-clip {split} split.")
        memberships: dict[FrameKey, tuple[str, ...]] = {}
        marks_by_view = {}
        for clip_id in clip_ids:
            tags, view_arrays, digests = read_clip(clip_id, manifest["clips"][clip_id], frozen["clips"][clip_id],
                                                   root, ball["score_threshold"], ball["subpixel_refine"])
            memberships.update(tags)
            marks_by_view.update(view_arrays)
            evidence_hashes[clip_id] = digests
        selected, pools = draw(split, memberships)
        counts[split] = {"eligible": pools, "selected": dict(Counter(selected.values())), "total": len(selected)}
        for (clip_id, camera, frame), assignment in selected.items():
            case_id = rank("case", clip_id, camera, frame)[:16]
            raw, raw_cells, peaks, cells, valid, reference, usable = marks_by_view[clip_id, camera]
            marks = private_marks(case_id, raw[frame], raw_cells[frame], peaks[frame], cells[frame], valid[frame],
                                  reference[frame] if usable[frame] else None)
            private_rows.append({"case_id": case_id, "split": split, "clip_id": clip_id, "camera": camera, "frame": frame,
                                 "assignment": assignment, "eligibility": memberships[clip_id, camera, frame], "marks": marks})
            clean_marks = [{"label": mark["label"], "xy_px": mark["xy_px"]} for mark in marks]
            review_rows.append({"case_id": case_id, "clip_id": clip_id, "camera": camera, "frame": frame, "marks": clean_marks})
    if len({row["case_id"] for row in private_rows}) != 600:
        raise ValueError("Expected 600 distinct audit cases.")
    args.output.mkdir(parents=True, exist_ok=False)
    write_json_atomic(args.output / "private-key.json", {
        "seed": SEED, "input_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(), "evidence": evidence_hashes,
        "summary": counts, "cases": sorted(private_rows, key=lambda row: row["case_id"]),
    })
    write_json_atomic(args.output / "render-input.json", sorted(review_rows, key=lambda row: row["case_id"]))


if __name__ == "__main__":
    main()
