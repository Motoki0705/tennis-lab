"""選手検出の採点。

正解の枠と予測を IoU 0.5 以上で一対一に対応させる。同じコマの選手以外の人（名前のない人も含む）も対応の相手に含め、
1 つの予測が重なった 2 人の両方に数えられないようにする。検出率は選手の枠だけで数える。
コートの位置による選手候補の絞り込みと、追跡より前の、検出器の出力そのものを採点する。
--reconstruction を付けると、選手の正解に 3D の身体を投影した枠を使う（主条件）。付けないと、既存の注釈の枠を使う。
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from labels import OVERLAP, PlayerBox, player_labels, reconstructed_players
from scipy.optimize import linear_sum_assignment

MODELS = {"yolov8x-640": "YOLOv8x（640）", "yolov8x-1280": "YOLOv8x（1280）", "dino-saved": "DINO", "rfdetr-l": "RF-DETR-L"}
MAIN = 0.30
THRESHOLDS = (0.05, 0.10, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.70)
HEIGHTS = (0, 40, 50, 60, 80, 120, 200, 2000)
FPS = 59.94
SAVED_DINO = "outputs/person_tracking/evaluate/court_selection/i964-fullframe-r6-20260929/sources/coco_fullframe_0.30"


def load(root: Path, mirror: Path, model: str, key: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """コマごとの区切り、枠、スコア。"""
    if model == "dino-saved":
        video, clip, camera = key.split("+")
        path = mirror / SAVED_DINO / video / clip / f"{camera}.npz"
    else:
        path = root / f"{model}_every1" / f"{key}.npz"
    data = np.load(path)
    return data["offsets"], data["boxes"], data["scores"]


def iou(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    low, high = np.maximum(left[:, None, :2], right[None, :, :2]), np.minimum(left[:, None, 2:], right[None, :, 2:])
    shared = np.clip(high - low, 0, None).prod(2)
    areas = [np.clip(boxes[:, 2:] - boxes[:, :2], 0, None).prod(1) for boxes in (left, right)]
    return shared / np.maximum(areas[0][:, None] + areas[1][None] - shared, 1e-9)


def matched(truth: np.ndarray, found: np.ndarray, limit: float = 0.5) -> np.ndarray:
    """正解の枠ごとに、対応した予測の IoU（なければ 0）。"""
    result = np.zeros(len(truth))
    if len(found):
        overlap = iou(truth, found)
        overlap[overlap < limit] = 0
        rows, columns = linear_sum_assignment(-overlap)
        result[rows] = overlap[rows, columns]
    return result


def recall(hits: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    total = int(mask.sum())
    return {"hit": int(hits[mask].sum()), "total": total, "recall": float(hits[mask].mean()) if total else float("nan")}


def miss_runs(players: list[PlayerBox], hits: np.ndarray, use: np.ndarray) -> dict[str, Any]:
    tracks: dict[tuple[str, str], list[tuple[int, bool]]] = defaultdict(list)
    for player, hit, wanted in zip(players, hits, use, strict=True):
        if wanted:
            tracks[player.key, player.person].append((player.frame, bool(hit)))
    lengths, longest = [], []
    for (key, person), rows in tracks.items():
        current, start, previous = 0, 0, -2
        for frame, hit in [*sorted(rows), (10**9, True)]:
            if current and (hit or frame != previous + 1):
                lengths.append(current)
                longest.append((current, key, person, start))
                current = 0
            if not hit:
                start = start if current else frame
                current += 1
            previous = frame
    values = np.array(lengths or [0])
    return {"runs": len(lengths), "median_frames": float(np.median(values)), "max_frames": int(values.max()),
            "max_seconds": float(values.max() / FPS), "longest": sorted(longest, reverse=True)[:8]}  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mirror", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reconstruction", type=Path, help="pseudo_boxes.py の出力")
    parser.add_argument("--iou", type=float, default=0.5)
    args = parser.parse_args()
    players, bystanders = player_labels(args.mirror)
    labelled = {(player.key, player.person, player.frame): player.box for player in players}
    if args.reconstruction:
        players = reconstructed_players(args.reconstruction, players, bystanders)
    frames: dict[tuple[str, int], list[int]] = defaultdict(list)
    for index, player in enumerate(players):
        frames[player.key, player.frame].append(index)
    use = np.array([not player.limbs_only for player in players])
    masks = {
        "all": use,
        "near": use & np.array([player.side == "near" for player in players]),
        "far": use & np.array([player.side == "far" for player in players]),
        "overlap": use & np.array([player.overlap >= OVERLAP for player in players]),
        "including_limbs_only": np.ones(len(players), bool),
    }
    names = ("measured_only", "interpolated_only") if args.reconstruction else ("original_labels_only", "supplement_only")
    for name, wanted in zip(names, (True, False), strict=True):
        masks[name] = use & np.array([player.original == wanted for player in players])
    heights = np.array([player.box[3] - player.box[1] for player in players])
    result: dict[str, Any] = {"iou": args.iou, "truth": "reconstruction" if args.reconstruction else "labels", "threshold": MAIN, "overlap_definition": OVERLAP, "models": {}}
    keys = sorted({player.key for player in players})
    for model in MODELS:
        found = {key: load(args.predictions, args.mirror, model, key) for key in keys}
        block: dict[str, Any] = {"by_threshold": {}}
        for threshold in THRESHOLDS:
            if model == "dino-saved" and threshold < 0.30:
                continue
            quality = np.zeros(len(players))
            for (key, frame), members in frames.items():
                offsets, boxes, scores = found[key]
                part = slice(offsets[frame], offsets[frame + 1])
                kept = boxes[part][scores[part] >= threshold]
                truth = np.stack([players[index].box for index in members])
                if (key, frame) in bystanders:
                    truth = np.concatenate((truth, bystanders[key, frame]))
                quality[members] = matched(truth, kept, args.iou)[: len(members)]
            hits = quality > 0
            entry: dict[str, Any] = {name: recall(hits, mask) for name, mask in masks.items()}
            entry["boxes_per_frame"] = sum(int((scores >= threshold).sum()) for _, _, scores in found.values()) / len(frames)
            block["by_threshold"][f"{threshold:.2f}"] = entry
            if threshold == MAIN:
                block["by_height"] = [{"from": low, "to": high, **{
                    side: recall(hits, masks[side] & (heights >= low) & (heights < high)) for side in ("near", "far")}}
                    for low, high in zip(HEIGHTS[:-1], HEIGHTS[1:], strict=True)]  # fmt: skip
                block["by_video"] = {key: {name: recall(hits, masks[name] & np.array([p.key == key for p in players]))
                                           for name in ("near", "far", "overlap")} for key in keys}  # fmt: skip
                block["miss_runs"] = {side: miss_runs(players, hits, masks[side]) for side in ("near", "far")}
                block["mean_iou_of_hits"] = float(quality[use & hits].mean())
                np.savez_compressed(args.output.with_name(f"{args.output.stem}_hits_{model}.npz"), hits=hits)
        result["models"][model] = block
    if args.reconstruction:  # 注釈の枠を「検出」とみなした値。3D の枠の誤差だけで下がる分が分かる。
        boxes = [labelled.get((player.key, player.person, player.frame)) for player in players]
        agreed = np.array([box is not None and iou(player.box[None], box[None])[0, 0] >= args.iou for player, box in zip(players, boxes, strict=True)])
        both = np.array([box is not None for box in boxes])
        result["labels_as_detections"] = {name: recall(agreed, mask & both) for name, mask in masks.items()}
        print("注釈の枠", {name: round(entry["recall"], 4) for name, entry in result["labels_as_detections"].items()}, "注釈がないコマ", int((use & ~both).sum()))
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=1))
    for model, block in result["models"].items():
        for threshold, entry in block["by_threshold"].items():
            line = " ".join(f"{name} {entry[name]['recall']:.4f} ({entry[name]['hit']}/{entry[name]['total']})" for name in ("all", "near", "far", "overlap"))
            print(f"{MODELS[model]:16s} {threshold} {line} 枠/コマ {entry['boxes_per_frame']:.1f}")


if __name__ == "__main__":
    main()
