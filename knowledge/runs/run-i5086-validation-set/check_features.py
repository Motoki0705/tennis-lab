"""TensorRT の姿勢と見た目の特徴を、#964 が保存した FP32 の特徴と同じ検出・同じ映像で比べ、追跡の ID が変わるかも調べる。"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from person_features import ENCODER, Extractor
from track_players import TRACKERS, extract_old, follow

from src.tasks.person_tracking.contracts import DetectionFeatures
from src.tasks.person_tracking.strongsort_offline import AFLink


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--saved", type=Path, required=True, help="#964 の特徴のフォルダ（i964-features-r7-20260930）")
    parser.add_argument("--data", type=Path, required=True, help="meiji_3cam/dataset")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--pose-engine", type=Path, required=True)
    parser.add_argument("--aflink", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--every", type=int, default=5)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    extractor, aflink = Extractor(args.root, args.pose_engine), AFLink(args.aflink)
    extract_old(args.output / "old")
    for path in sorted((args.saved / ENCODER).rglob("*.npz"))[:: args.every]:
        video, clip, camera = path.parent.parent.name, path.parent.name, path.name.split(".")[0]
        with np.load(path) as file:
            data, offsets = {key: file[key] for key in ("rows", "boxes", "scores", "poses", "embeddings", "appearance_valid")}, file["offsets"]
        spans = list(zip(offsets, offsets[1:], strict=False))
        old = [DetectionFeatures(index, *(value[first:last] for value in data.values())) for index, (first, last) in enumerate(spans)]
        start = time.perf_counter()
        media = args.data / "videos" / video / "clips" / clip / "media" / f"{camera}.mp4"
        places = [np.arange(first, last) for first, last in spans]
        new = extractor.video(media, places, data["boxes"], data["scores"])
        seconds = time.perf_counter() - start
        new = [DetectionFeatures(a.frame, b.rows, a.boxes, a.scores, a.poses, a.embeddings, a.appearance_valid) for a, b in zip(new, old, strict=True)]
        poses, vectors = np.concatenate([item.poses for item in new]), np.concatenate([item.embeddings for item in new])
        sure = (poses[..., 2] >= 0.3) & (data["poses"][..., 2] >= 0.3)
        moved = np.hypot(*(poses[..., :2] - data["poses"][..., :2])[sure].T)
        cosine = (vectors * data["embeddings"]).sum(1)[data["appearance_valid"]]
        result = {"video": f"{video}/{clip}/{camera}", "people": len(poses), "ms_per_person": round(1000 * seconds / len(poses), 2),
                  "joint_px_median_p95_p99": np.percentile(moved, [50, 95, 99]).round(2).tolist(), "cosine_p1_p0.1": np.percentile(cosine, [1, 0.1]).round(5).tolist(),
                  "same_valid": bool((np.concatenate([item.appearance_valid for item in new]) == data["appearance_valid"]).all())}  # fmt: skip
        for method in TRACKERS:
            one, two = (follow(frames, method, 59.94005994005994, args.output / "old", aflink) for frames in (old, new))
            # 検出ごとの軌跡 ID の組で比べる。同じ ID の並びでなくても、同じ検出がまとまっていれば一致と数える
            owners = [{int(row): track for track in range(len(found[0])) for row in found[2][track][found[2][track] >= 0]} for found in (one, two)]
            pairs = Counter((owners[0].get(row), owners[1].get(row)) for row in owners[0].keys() | owners[1].keys())
            best = Counter({left: max(count for (a, _), count in pairs.items() if a == left) for left in {a for a, _ in pairs}})
            result[method] = {"tracks": [len(one[0]), len(two[0])], "boxes": sum(pairs.values()), "boxes_in_another_track": sum(pairs.values()) - sum(best.values())}
        print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
