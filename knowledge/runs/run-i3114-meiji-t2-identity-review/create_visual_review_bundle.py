"""Prepare only source evidence and questions for the Meiji T2 visual reviewer."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from src.tennis_scene.multiview_tracking.schema import PoseTracks
from src.tennis_scene.pipeline.components.people.person_detection import (
    PersonDetectionOutput,
)
from src.tennis_scene.pipeline.components.people.person_features import (
    PersonPoseFeaturesOutput,
    require_alignment,
)
from src.tennis_scene.pipeline.storage.codec import ArtifactCodec
from src.tennis_scene.player_identity.meiji_tracking_inputs import (
    GROUND_TRUTH_SHA256,
    REGISTRY_IDS,
    MeijiTrackingClip,
    load_meiji_tracking_clips,
    read_tracking_manifest,
    separate_identity_output,
    tracking_from_ref,
)
from src.tennis_scene.player_identity.remap_tracking import SelectedTrackRows
from src.tennis_scene.player_identity.visual_review import (
    BUNDLE_FILE,
    REVIEW_METHOD,
    read_review_bundle,
    require_blind_review_workspace,
)
from src.utils.checksum import dual_sha256
from src.utils.inference_benchmark_inputs import read_pinned_json
from src.utils.io import write_json_atomic
from src.utils.video.reader import RandomAccessVideoReader

CONTEXT = 5
SAMPLE_STEP = 24
PAGE_FRAMES = 7
TILE_W, TILE_H = 250, 190
COCO_EDGES = (
    (5, 6),
    (5, 7),
    (7, 9),
    (6, 8),
    (8, 10),
    (5, 11),
    (6, 12),
    (11, 12),
    (11, 13),
    (12, 14),
    (13, 15),
    (14, 16),
)


def _requested_frames(start: int, end: int, length: int) -> list[int]:
    return sorted(
        set(range(max(0, start - CONTEXT), min(length, start + CONTEXT + 1)))
        | set(range(start, end, SAMPLE_STEP))
        | set(range(max(0, end - CONTEXT - 1), min(length, end + CONTEXT)))
    )


def _text(tile: NDArray[np.uint8], value: str) -> None:
    cv2.putText(
        tile,
        value,
        (3, 14),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (240, 240, 240),
        1,
        cv2.LINE_AA,
    )


def _place(panel: NDArray[np.uint8], crop: NDArray[np.uint8]) -> None:
    height, width = crop.shape[:2]
    scale = min(panel.shape[0] / height, panel.shape[1] / width)
    resized = cv2.resize(
        crop,
        (max(1, round(width * scale)), max(1, round(height * scale))),
        interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC,
    )
    rows, cols = resized.shape[:2]
    x = (panel.shape[1] - cols) // 2
    panel[:rows, x : x + cols] = resized


def _panel(
    image: NDArray[np.uint8],
    label: str,
    box: NDArray[np.float32] | None,
    pose: NDArray[np.float32] | None,
) -> NDArray[np.uint8]:
    tile = np.zeros((TILE_H, TILE_W, 3), np.uint8)
    _text(tile, label)
    if box is None or pose is None:
        _place(tile[19:, :], image)
        return tile

    x1, y1, x2, y2 = box.tolist()
    dx, dy = max(8, round((x2 - x1) * 0.22)), max(8, round((y2 - y1) * 0.16))
    h, w = image.shape[:2]
    left, top = max(0, int(x1) - dx), max(0, int(y1) - dy)
    right, bottom = min(w, int(x2) + dx), min(h, int(y2) + dy)
    if left >= right or top >= bottom:
        raise ValueError(f"Selected detection outside source image: {label}")
    crop = image[top:bottom, left:right]
    overlay = crop.copy()
    pts = np.rint(pose[:, :2] - [left, top]).astype(int)
    visible = pose[:, 2] >= 0.15
    color = (0, 225, 255)
    for a, b in COCO_EDGES:
        if visible[a] and visible[b]:
            cv2.line(overlay, tuple(pts[a]), tuple(pts[b]), color, 1, cv2.LINE_AA)
    for point in pts[visible]:
        cv2.circle(overlay, tuple(point), 2, color, -1)
    _place(tile[19:, : TILE_W // 2 - 1], crop)
    _place(tile[19:, TILE_W // 2 + 1 :], overlay)
    return tile


def _range_from_mask(mask: NDArray[np.bool_], first: int) -> list[list[int]]:
    return (
        np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2) + first
    ).tolist()


def _requests(
    clip: MeijiTrackingClip,
    tracks: PoseTracks,
    windows: list[tuple[int, int, int]],
) -> list[dict[str, Any]]:
    selected = SelectedTrackRows.from_tracks(tracks)
    positions = {int(t): p for p, t in enumerate(selected.track_ids)}
    requests = []
    for track_id, start, end in windows:
        p = positions[track_id]
        first, last = (
            max(0, start - CONTEXT),
            min(clip.source.num_frames, end + CONTEXT),
        )
        frames = _requested_frames(start, end, clip.source.num_frames)
        samples = {}
        for frame in frames:
            first_row, stop_row = tracks.frame_offsets[frame : frame + 2]
            slot = np.flatnonzero(tracks.track_ids[first_row:stop_row] == track_id)
            candidate = (
                int(tracks.candidate_indices[first_row + slot[0]]) if slot.size else -1
            )
            samples[frame] = {
                "frame": frame,
                "candidate_index": candidate if candidate >= 0 else None,
                "source_rows": {
                    camera: int(selected.source_rows[p, v, frame])
                    for v, camera in enumerate(clip.source.camera_ids)
                },
                "boxes_xyxy": {},
            }
        requests.append(
            {
                "clip_id": clip.source.clip_id,
                "player_track_id": track_id,
                "local_player_index": p,
                "start_frame": start,
                "end_frame": end,
                "reviewable_intervals": _range_from_mask(
                    (selected.source_rows[p, :, first:last] >= 0).any(axis=0), first
                ),
                "samples": samples,
            }
        )
    return requests


def _render(
    clip: MeijiTrackingClip,
    requests: list[dict[str, Any]],
    v5: Path,
    output: Path,
) -> None:
    frames = sorted({frame for request in requests for frame in request["samples"]})
    panels: dict[tuple[int, str, int], NDArray[np.uint8]] = {}
    for media, video in zip(clip.row["cameras"], clip.source.videos, strict=True):
        camera = video.camera_id
        media_path = v5 / media["path"]
        if (media["camera_id"], dual_sha256(media_path)) != (camera, video.sha256):
            raise ValueError(
                f"{clip.source.clip_id}/{camera}: source video differs from its pin"
            )
        observations = []
        for node, value_type in (
            (f"person_detection/{camera}", PersonDetectionOutput),
            (f"person_pose_features/{camera}", PersonPoseFeaturesOutput),
        ):
            desc = clip.observations.descriptor(node)
            ref = clip.observations.references[node]
            observations.append(
                ArtifactCodec(value_type).load(
                    desc["payload"],
                    (clip.observations.root / ref["path"]).parent,
                    desc["arrays"],
                )
            )
        det, poses = observations
        require_alignment(video, det, poses)
        with RandomAccessVideoReader(media_path) as reader:
            for frame in frames:
                image = reader.read(frame)
                for request in requests:
                    sample = request["samples"].get(frame)
                    if sample is None:
                        continue
                    track_id = request["player_track_id"]
                    row = sample["source_rows"][camera]
                    if (
                        row >= 0
                        and not det.frame_offsets[frame]
                        <= row
                        < det.frame_offsets[frame + 1]
                    ):
                        raise ValueError(
                            f"{clip.source.clip_id}/{camera}: detector row outside the frame"
                        )
                    box, pose = (
                        (det.boxes_xyxy[row], poses.keypoints[row])
                        if row >= 0
                        else (None, None)
                    )
                    sample["boxes_xyxy"][camera] = (
                        box.tolist() if box is not None else None
                    )
                    label = (
                        f"{camera}  f{frame}  row {row}"
                        if row >= 0
                        else f"{camera}  f{frame}  no selected row"
                    )
                    key = track_id, camera, frame
                    if key not in panels:
                        panels[key] = _panel(image, label, box, pose)

    name = clip.source.clip_id.split("/")[1]
    for request in requests:
        track_id, first = request["player_track_id"], request["start_frame"]
        sample_frames = list(request["samples"])
        images = []
        for page, start in enumerate(range(0, len(sample_frames), PAGE_FRAMES)):
            this_page = sample_frames[start : start + PAGE_FRAMES]
            sheet = np.vstack(
                [
                    np.hstack([panels[track_id, camera, f] for f in this_page])
                    for camera in clip.source.camera_ids
                ]
            )
            filename = f"{name}_track{track_id}_f{first}_{page:02d}.png"
            if not cv2.imwrite(str(output / filename), sheet):
                raise OSError(f"Could not write review image {filename}")
            images.append({"path": filename, "frames": this_page})
        request["images"] = images
        request["samples"] = list(request["samples"].values())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "v4",
        "v5",
        "observations",
        "old-tracking",
        "tracking",
        "work",
        "output",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument(
        "--source-gt", type=Path,
        default=Path("knowledge/runs/run-i2746-cross-clip-player-id-ablation/gt_cross_clip.json"),
    )
    args = parser.parse_args()
    output = separate_identity_output(
        args.output,
        args.work,
        args.tracking,
        args.old_tracking,
        args.v4,
        args.v5,
        args.observations,
        args.source_gt,
    )
    if not args.tracking.resolve().is_relative_to(args.work.resolve(strict=True)):
        raise ValueError("Tracking must be inside the inspected review work area")
    if output.exists():
        raise FileExistsError(
            "Use an empty destination for the independent review bundle"
        )
    require_blind_review_workspace(args.work)

    cv2.setNumThreads(1)
    clips = load_meiji_tracking_clips(args.v5, args.observations)
    refs = read_tracking_manifest(args.tracking / "tracking_manifest.json")
    overlap = import_module(
        "knowledge.runs.run-i3114-meiji-t2-identity-review.tracking_identity",
    ).build_tracking_annotations(
        clips,
        args.tracking,
        refs,
        v4=args.v4,
        v5=args.v5,
        old_tracking=args.old_tracking,
        source_gt=args.source_gt,
    ).audit
    by_clip = defaultdict(list)
    for clip_id, record in overlap["clips"].items():
        for track in record["tracks"]:
            for start, end in track["unknown_observed_intervals"]:
                by_clip[clip_id].append((track["player_track_id"], start, end))
    anchor_descriptions = read_pinned_json(args.source_gt, GROUND_TRUTH_SHA256)[
        "player_definitions"
    ]

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".meiji-visual-", dir=output.parent) as temp:
        stage = Path(temp)
        all_requests = []
        for clip in clips:
            clip_id = clip.source.clip_id
            if clip_id not in by_clip:
                continue
            tracks = tracking_from_ref(clip, args.tracking, refs[clip_id])
            requests = _requests(clip, tracks, by_clip[clip_id])
            _render(clip, requests, args.v5, stage)
            all_requests.extend(requests)
            print(f"{clip_id} {len(requests)} review intervals", flush=True)
        (stage / "REVIEW.md").write_bytes(
            Path(__file__).with_name("REVIEW.md").read_bytes()
        )
        write_json_atomic(
            stage / BUNDLE_FILE,
            {
                "schema_version": 1,
                "method": REVIEW_METHOD,
                "tracking_sha256": overlap["tracking_sha256"],
                "source_gt_sha256": GROUND_TRUTH_SHA256,
                "question": "Which player is supported by the synchronized source observations in each requested interval?",
                "choices": [*REGISTRY_IDS, None],
                "player_definitions": anchor_descriptions,
                "requests": all_requests,
                "files": {
                    path.name: dual_sha256(path) for path in sorted(stage.iterdir())
                },
            },
        )
        bundle_sha256 = dual_sha256(stage / BUNDLE_FILE)
        read_review_bundle(stage, bundle_sha256)
        require_blind_review_workspace(args.work)
        stage.rename(output)
    print(
        json.dumps(
            {
                "bundle_sha256": bundle_sha256,
                "intervals": len(all_requests),
                "clips": len(by_clip),
                "observed_frames": sum(
                    r["end_frame"] - r["start_frame"] for r in all_requests
                ),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
