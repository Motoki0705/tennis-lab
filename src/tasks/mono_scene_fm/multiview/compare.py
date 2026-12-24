"""Do detections and keypoints of a new run repeat the saved ones of match_001?

Both sides must use the same weights and preprocessing. The remaining difference
comes from the runtime (engine, precision, batch). CPU only.

The decision uses the four players in the 768x448 pixels that a scene model reads.
Its limits are in experiments/E028.md and were set before the first run.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment

from src.tennis_scene.analytics.ingest.input_files import FileRef, file_sha256
from src.tennis_scene.multiview_scene.inputs import read_payload
from src.tennis_scene.pipeline.components.people.person_detection import (
    PersonDetectionOutput,
)
from src.tennis_scene.pipeline.components.people.person_features import (
    PersonPoseFeaturesOutput,
)
from src.tennis_scene.visualization.review.store import StoreReader
from src.utils.io import save_json

from ..features.inputs import MATCH, Row, VideoInputs
from ..skeleton.build import observe
from ..skeleton.store import SkeletonStore
from ..skeleton.tracks import View
from .people import REFERENCE, STAGES, essential

IOU = 0.5
VISIBLE = 0.15  # threshold of the 2D skeleton input
LIMITS = dict(median_px=0.4, p95_px=2.0, validity_changed=0.03)


def iou(a: NDArray[np.float32], b: NDArray[np.float32]) -> NDArray[np.float64]:
    low = np.maximum(a[:, None, :2], b[None, :, :2])
    high = np.minimum(a[:, None, 2:], b[None, :, 2:])
    shared = np.prod((high - low).clip(0), -1, dtype=np.float64)
    area = [np.prod(x[:, 2:] - x[:, :2], -1, dtype=np.float64) for x in (a, b)]
    result: NDArray[np.float64] = shared / (area[0][:, None] + area[1][None] - shared)
    return result


def match_rows(
    old: PersonDetectionOutput, new: PersonDetectionOutput
) -> NDArray[np.int64]:
    """Pairs [N,2] of detector rows of the same person in the same frame."""
    if len(old.frame_offsets) != len(new.frame_offsets):
        raise ValueError("The two runs have different frame counts")
    pairs = []
    for t in range(len(old.frame_offsets) - 1):
        a, b = (slice(*d.frame_offsets[t : t + 2]) for d in (old, new))
        overlap = iou(old.boxes_xyxy[a], new.boxes_xyxy[b])
        for i, j in zip(*linear_sum_assignment(-overlap), strict=True):
            if overlap[i, j] >= IOU:
                pairs.append((a.start + i, b.start + j))
    return np.array(pairs, np.int64).reshape(-1, 2)


def quantiles(values: NDArray[np.floating]) -> Row:
    if not values.size:
        return dict(count=0)
    q = np.asarray(np.percentile(values, [50, 95, 99, 100])).tolist()
    return dict(
        count=int(values.size),
        **dict(zip(("median", "p95", "p99", "max"), q, strict=True)),
    )


def compare_view(
    old: tuple[PersonDetectionOutput, PersonPoseFeaturesOutput],
    new: tuple[PersonDetectionOutput, PersonPoseFeaturesOutput],
) -> Row:
    """Pixels are those of the 1920x1080 video."""
    pairs = match_rows(old[0], new[0])
    a, b = pairs.T
    boxes = np.abs(old[0].boxes_xyxy[a] - new[0].boxes_xyxy[b]).max(-1)
    p, q = old[1].keypoints[a], new[1].keypoints[b]
    seen = (p[..., 2] >= VISIBLE, q[..., 2] >= VISIBLE)
    move = np.linalg.norm(p[..., :2] - q[..., :2], axis=-1)[seen[0] & seen[1]]
    return dict(
        saved=len(old[0].confidence),
        new=len(new[0].confidence),
        paired=len(pairs),
        box_px=quantiles(boxes),
        keypoint_px=quantiles(move),
        visibility_changed=float((seen[0] != seen[1]).mean()) if len(pairs) else None,
        confidence=quantiles(np.abs(old[0].confidence[a] - new[0].confidence[b])),
    )


def compare_skeletons(old: NDArray[np.float32], new: Mapping[str, np.ndarray]) -> Row:
    """``old`` is [F,4,17,(u,v,score,valid)] of the version the models were trained on."""
    seen = old[..., 3] > 0, new["valid"]
    both = seen[0] & seen[1]
    move = np.linalg.norm(old[..., :2] - new["uv"], axis=-1)[both]
    either = (seen[0] | seen[1]).sum()
    return dict(
        joints=quantiles(move),
        validity_changed=float((seen[0] != seen[1]).sum() / either),
    )


def accepted(rows: Sequence[Row]) -> bool:
    """Every camera must stay inside the limits."""
    return all(
        r["joints"]["count"] > 0
        and r["joints"]["median"] <= LIMITS["median_px"]
        and r["joints"]["p95"] <= LIMITS["p95_px"]
        and r["validity_changed"] <= LIMITS["validity_changed"]
        for r in rows
    )


def players(data: Path, skeletons: Path, index: Path, checkpoint: Path) -> Row:
    """The same tracking and slot rules on the new observations."""
    source = VideoInputs(data)
    store = SkeletonStore(source, skeletons)
    result = {}
    for row in source.rows:
        if row["clip"] != REFERENCE:
            continue
        table = source.read(row)
        view = View(FileRef(index, file_sha256(index)), row["camera"], {})
        arrays, _ = observe(view, table, checkpoint)
        result[row["camera"]] = compare_skeletons(
            store.read(row, table).joints.numpy(), arrays
        )
    return result


def models(index: Path, node: str) -> object:
    entry = json.loads(index.read_bytes())["artifacts"][node]
    doc = FileRef.from_manifest(index.parent, entry).read_json()
    return essential(doc["identity"]["settings"]["models"])


def compare(old: Path, new: Path) -> Row:
    """Two ``scene.json`` files of the same videos."""
    readers = StoreReader(old), StoreReader(new)
    videos = [[v["sha256"] for v in r.source["videos"]] for r in readers]
    if videos[0] != videos[1]:
        raise ValueError("The two runs read different videos")
    result: Row = {}
    for video in readers[0].source["videos"]:
        camera = video["camera_id"]
        for stage in STAGES:
            node = f"{stage}/{camera}"
            if models(old, node) != models(new, node):
                raise ValueError(f"{node}: other weights or preprocessing")
        views = [
            (
                read_payload(
                    r,
                    f"person_detection/{camera}",
                    "person_detections",
                    2,
                    PersonDetectionOutput,
                ),
                read_payload(
                    r,
                    f"person_pose_features/{camera}",
                    "person_pose_features",
                    2,
                    PersonPoseFeaturesOutput,
                ),
            )
            for r in readers
        ]
        result[camera] = compare_view(views[0], views[1])
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("store", type=Path, help="Store of people observe --match")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument(
        "--skeletons", type=Path, required=True, help="2D skeleton version of match_001"
    )
    parser.add_argument("--aflink", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    saved = args.data / MATCH / "clips" / REFERENCE / "scene" / "scene.json"
    index = args.store / "scene.json"
    detections = compare(saved, index)
    skeletons = players(args.data, args.skeletons, index, args.aflink)
    result = dict(
        clip=REFERENCE,
        limits=LIMITS,
        accepted=accepted(list(skeletons.values())),
        players_768x448=skeletons,
        detections_1920x1080=detections,
    )
    save_json(result, args.output)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
