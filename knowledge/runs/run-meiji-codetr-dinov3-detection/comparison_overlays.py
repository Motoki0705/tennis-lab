"""Render matched source crops for paired detection gains and losses."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.tennis_scene.evaluation.player_pose.bundle import pinned_file
from src.utils.checksum import dual_sha256
from src.utils.geometry.bbox import pairwise_iou
from src.utils.video.reader import RandomAccessVideoReader

PANELS = (
    (("dino-swin-l", "pt16"), "DINO Swin-L PT16"),
    (("ecdet-l-o365", "pt16"), "ECDet-L O365 PT16"),
    (("codino-swin-l", "pt16"), "Co-DINO Swin-L PT16"),
    (("codino-vit-l", "pt16"), "Co-DINO ViT-L PT16"),
)
WIDTH, HEIGHT = 260, 162
TARGET = (230, 108, 230)
DETECTION = (92, 215, 248)
MATCH = (88, 225, 129)
BACKGROUND = (25, 26, 32)


def choose_examples(reference: Any, results: dict) -> dict[str, list[int]]:
    baseline, swin, vit = (results[case].hits[:, 0] for case, _ in PANELS[1:])
    difficult = (
        reference.groups["overlap"]
        | reference.groups["likely_occlusion"]
        | reference.groups["image_edge"]
    )
    keys = [
        key for key in reference.rows_by_frame for _ in reference.frames[key].player_ids
    ]
    selected = {}
    for name, mask, both in (
        ("gain", ~baseline & (swin | vit), swin & vit),
        ("loss", baseline & (~swin | ~vit), ~swin & ~vit),
    ):
        ranking = sorted(
            np.flatnonzero(mask),
            key=lambda i: (-int(both[i]), -int(difficult[i]), int(i)),
        )
        views = set()
        rows = []
        for row in ranking:
            key = keys[row]
            view = (key.clip_id, key.camera_id)
            if view in views:
                continue
            rows.append(int(row))
            views.add(view)
            if len(rows) == 2:
                break
        if len(rows) < 2:
            raise ValueError(
                f"Fewer than two distinct views with a paired detection {name}"
            )
        selected[name] = rows
    return selected


def _crop_bounds(box: np.ndarray, size: tuple[int, int]) -> tuple[int, int, int, int]:
    width, height = size
    cx, cy = (box[:2] + box[2:]) / 2
    dx, dy = box[2:] - box[:2]
    crop_height = min(height, max(136, int(dy * 2.25), int(dx * 2.25 * HEIGHT / WIDTH)))
    crop_width = min(width, int(crop_height * WIDTH / HEIGHT))
    x = int(np.clip(cx - crop_width / 2, 0, width - crop_width))
    y = int(np.clip(cy - crop_height / 2, 0, height - crop_height))
    return x, y, x + crop_width, y + crop_height


def _rectangle(
    panel: np.ndarray,
    box: np.ndarray,
    crop: tuple[int, int, int, int],
    color: tuple,
    line: int,
) -> None:
    x, y, right, bottom = crop
    if box[2] <= x or box[3] <= y or box[0] >= right or box[1] >= bottom:
        return
    coords = (box - np.tile([x, y], 2)) * np.tile(
        [WIDTH / (right - x), HEIGHT / (bottom - y)], 2
    )
    a, b, c, d = (
        np.rint(coords)
        .clip(0, [WIDTH - 1, HEIGHT - 1, WIDTH - 1, HEIGHT - 1])
        .astype(int)
    )
    cv2.rectangle(panel, (a, b), (c, d), color, line, cv2.LINE_AA)


def _label(
    image: np.ndarray,
    value: str,
    x: int,
    y: int,
    *,
    small: bool = False,
    color: tuple = (243, 245, 248),
) -> None:
    cv2.putText(
        image,
        value,
        (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44 if small else 0.51,
        color,
        1,
        cv2.LINE_AA,
    )


def render_examples(
    media: Path,
    output: Path,
    doc: dict,
    reference: Any,
    predictions: dict,
    results: dict,
) -> list[dict]:
    source = {clip["clip_id"]: clip for clip in doc["clips"]}
    indices = {
        row: (key, row - span.start)
        for key, span in reference.rows_by_frame.items()
        for row in range(span.start, span.stop)
    }
    verified = {}
    overlays = []
    cv2.setNumThreads(1)
    for kind, selected in choose_examples(reference, results).items():
        for number, row in enumerate(selected, 1):
            key, local = indices[row]
            clip = source[key.clip_id]
            camera = next(
                spec
                for spec in clip["source_videos"]
                if spec["camera_id"] == key.camera_id
            )
            if camera["path"] not in verified:
                verified[camera["path"]] = pinned_file(media, camera)
            with RandomAccessVideoReader(verified[camera["path"]]) as reader:
                image = reader.read(key.source_frame)
            if (
                image.shape != (clip["height"], clip["width"], 3)
                or image.dtype != np.uint8
            ):
                raise ValueError(f"Video shape differs from evaluation image {key}")

            target_box = reference.boxes[row]
            player = int(reference.frames[key].player_ids[local])
            crop = _crop_bounds(target_box, (clip["width"], clip["height"]))
            x, y, right, bottom = crop
            pixels = cv2.resize(
                image[y:bottom, x:right], (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA
            )
            canvas = np.full(
                (HEIGHT + 84, len(PANELS) * (WIDTH + 2) - 2, 3), BACKGROUND, np.uint8
            )
            token = f"{Path(key.clip_id).name} / {key.camera_id} / frame {key.source_frame} / player {player}"
            caption = (
                "Gain against ECDet-L" if kind == "gain" else "Loss against ECDet-L"
            )
            _label(canvas, f"{caption}   |   {token}", 8, 22)
            results_at_frame = {}
            for index, (case, label) in enumerate(PANELS):
                x_panel = index * (WIDTH + 2)
                _label(canvas, label, x_panel + 6, 47, small=True)
                panel = pixels.copy()
                prediction = predictions[case][key]
                candidates = prediction.boxes_xyxy[prediction.scores >= 0.50]
                for box in candidates:
                    _rectangle(panel, box, crop, DETECTION, 1)
                _rectangle(panel, target_box, crop, TARGET, 2)
                match = results[case].matched_boxes[row]
                iou = None
                if results[case].hits[row, 0]:
                    _rectangle(panel, match, crop, MATCH, 2)
                    iou = float(pairwise_iou(target_box[None], match[None])[0, 0])
                canvas[54 : HEIGHT + 54, x_panel : x_panel + WIDTH] = panel
                _label(
                    canvas,
                    "No match at IoU 0.50" if iou is None else f"Matched IoU {iou:.3f}",
                    x_panel + 6,
                    HEIGHT + 72,
                    small=True,
                    color=DETECTION if iou is None else MATCH,
                )
                results_at_frame["/".join(case)] = {
                    "matched_iou": iou,
                    "eligible_candidate_rows": len(candidates),
                }

            name = f"overlay-{kind}-{number}.png"
            file = output / name
            if not cv2.imwrite(str(file), canvas, [cv2.IMWRITE_PNG_COMPRESSION, 9]):
                raise OSError(f"Could not write {file}")
            if file.stat().st_size > 512 * 1024:
                raise ValueError(f"Overlay exceeds the knowledge figure limit: {file}")
            overlays.append(
                {
                    "path": name,
                    "sha256": dual_sha256(file),
                    "bytes": file.stat().st_size,
                    "kind": kind,
                    **key._asdict(),
                    "player_id": player,
                    "crop_xyxy": crop,
                    "reference_xyxy": target_box.tolist(),
                    "strata": [
                        name
                        for name in (
                            "overlap",
                            "likely_occlusion",
                            "image_edge",
                            "small",
                        )
                        if reference.groups[name][row]
                    ],
                    "source_video_sha256": camera["sha256"],
                    "score_floor": 0.50,
                    "conditions": results_at_frame,
                }
            )
    return overlays
