"""検証セットでの、球検出と選手検出の採点。数え方は前回（run-i5086-2d-limits）と同じ関数を使う。"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
from ball_truth import final_truth, read_supplement
from summaries import f1, ratio, report, total

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "run-i5086-2d-limits"))
from labels import OVERLAP, VISIBLE, intersection  # noqa: E402
from score_ball import BINS, MAIN, WIDE, run_summary, runs, tally  # noqa: E402
from score_people import HEIGHTS, matched  # noqa: E402

BALL = {"tracknetv2": "TrackNet V2", "wasb": "WASB", "totnet": "TOTNet"}
PEOPLE = {"yolov8x-640": "YOLOv8x（640）", "yolov8x-1280": "YOLOv8x（1280）", "dino-swinl": "DINO", "rfdetr-l": "RF-DETR-L"}
SETTING = "in288_src720_stride1_every1_trt16"
POSE_GAP = 30  # 姿勢を測れない区間がこのコマ数（0.5 秒）を超える間は、選手の枠を採点しない
SCORE, IOU, LOOSE = 0.30, 0.5, 0.3
SIDES = ("near", "far")


def name_of(row: dict, camera: str) -> str:
    return f"{row['clip'].replace('/', '+')}+{camera}"


def filled(counts: list[dict[str, int]], ending: str) -> list[str]:
    """正解が 1 つでもある区分。正解のない区分の割合は決まらないので、0% と書かずに出力しない。"""
    return [name.removesuffix(ending) for name in counts[0] if name.endswith(ending) and sum(count[name] for count in counts)]


def ball_clip(args: argparse.Namespace, supplement: dict, row: dict) -> dict[str, Any]:
    """1 クリップの件数と、見逃しが続いた長さ。"""
    truth = final_truth(args.matches, args.imported, args.reconstruction, row, supplement)
    counts: dict[str, dict[str, int]] = {}
    lengths: dict[str, dict[str, list[int]]] = {}
    for model in BALL:
        for output in ("every1", "every3"):
            for tolerance in (MAIN, WIDE):
                count: dict[str, int] = {}
                for camera, video in truth.items():
                    with np.load(args.ball / model / SETTING / f"{name_of(row, camera)}.npz") as file:
                        if output not in file.files:
                            continue
                        prediction = file[output]
                    if len(prediction) != len(video.state):
                        raise ValueError(f"{model}/{name_of(row, camera)}: {len(prediction)} predictions for {len(video.state)} frames")
                    part = tally(prediction, video, np.ones(len(video.state), bool), tolerance)
                    masks = {"all": np.ones(len(video.state), bool), **{side: video.side == side for side in SIDES}, "labelled": video.original}
                    for low, high in zip(BINS, BINS[1:], strict=False):
                        for side in SIDES:
                            masks[f"{side}_{low}"] = (video.side == side) & (video.diameter_px >= low) & (video.diameter_px < high)
                    for mask_name, mask in masks.items():
                        for field in ("hit", "visible"):
                            count[f"{mask_name}_{field}"] = count.get(f"{mask_name}_{field}", 0) + int((part[field] & mask).sum())
                    given = sum(int(part[field].sum()) for field in ("hit", "wrong_place", "false_out"))
                    count["given"] = count.get("given", 0) + given
                    if output == "every1" and tolerance == MAIN:
                        for side in SIDES:
                            missed = runs(part["visible"] & ~part["hit"], part["visible"] & (video.side == side))
                            lengths.setdefault(model, {}).setdefault(side, []).extend(missed)
                if count:
                    counts[f"{model} {output} {tolerance:g}px"] = count
    states = {state: sum(int((video.state == state).sum()) for video in truth.values()) for state in ("visible", "out_of_frame", "excluded")}
    return {"counts": counts, "lengths": lengths, "states": states}


def people_clip(args: argparse.Namespace, row: dict) -> dict[str, Any]:
    with np.load(args.players / f"{row['clip'].replace('/', '+')}.npz") as file:
        boxes, full, gap, near = (file[name] for name in ("boxes", "full", "gap", "near"))
    area, whole = (np.clip(value[..., 2:] - value[..., :2], 0, None).prod(-1) for value in (boxes, full))
    reliable = np.isfinite(full).all(-1) & (gap <= POSE_GAP) & (area > 0)
    use = reliable & (area >= VISIBLE * whole)
    height = boxes[..., 3] - boxes[..., 1]
    players, _, frames = use.shape
    counts: dict[str, dict[str, int]] = {}
    left_out = {"scored": int(use.sum()), "long_gap": int((gap > POSE_GAP).sum()), "outside": int((reliable & ~use).sum() + ((gap <= POSE_GAP) & (area <= 0)).sum())}
    for index, camera in enumerate(row["cameras"]):
        here, scored = boxes[:, index], use[:, index]
        shared = np.zeros((players, frames))
        for frame in range(frames):
            present = np.flatnonzero(reliable[:, index, frame])
            for player in present:
                others = present[present != player]
                if len(others):
                    shared[player, frame] = intersection(here[player, frame], here[others, frame]).max() / area[player, index, frame]
        side = np.broadcast_to(near[:, index, None], scored.shape)
        masks = {"all": scored, "near": scored & side, "far": scored & ~side, "overlap": scored & (shared >= OVERLAP), "measured": scored & (gap[:, index] == 0)}
        for low, high in zip(HEIGHTS, HEIGHTS[1:], strict=False):
            masks[f"far_{low}"] = masks["far"] & (height[:, index] >= low) & (height[:, index] < high)
        for model in PEOPLE:
            with np.load(args.people / f"{model}_every1_trt16" / f"{name_of(row, camera)}.npz") as file:
                offsets, found, scores = file["offsets"], file["boxes"], file["scores"]
            if len(offsets) != frames + 1:
                raise ValueError(f"{model}/{name_of(row, camera)}: {len(offsets) - 1} frames, expected {frames}")
            for label, limit in (("", IOU), (" iou30", LOOSE)):
                hits = np.zeros(scored.shape, bool)
                for frame in np.flatnonzero(scored.any(0)):
                    present = np.flatnonzero(reliable[:, index, frame])
                    span = slice(offsets[frame], offsets[frame + 1])
                    hits[present, frame] = matched(here[present, frame], found[span][scores[span] >= SCORE], limit) > 0
                count = counts.setdefault(model + label, {})
                for name, mask in masks.items():
                    for field, value in (("hit", hits & mask), ("total", mask)):
                        count[f"{name}_{field}"] = count.get(f"{name}_{field}", 0) + int(value.sum())
    return {"counts": counts, "frames": left_out}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("ball", "people"))
    parser.add_argument("--manifest", type=Path, default=Path(__file__).with_name("validation_set.json"))
    parser.add_argument("--supplement", type=Path, default=Path(__file__).with_name("ball_supplement.json"))
    for name in ("matches", "imported", "reconstruction", "players", "ball", "people"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    clips = json.loads(args.manifest.read_text())["clips"]
    work = partial(ball_clip, args, read_supplement(args.supplement)) if args.task == "ball" else partial(people_clip, args)
    with ProcessPoolExecutor(8) as pool:
        parts = list(pool.map(work, clips))
    setups = [row["setup"] for row in clips]
    result: dict[str, Any] = {"clips": {}, "models": {}}
    for row, part in zip(clips, parts, strict=True):  # 球径・身長別の内訳は全体の集計だけに残す
        result["clips"][row["clip"]] = {model: {name: value for name, value in count.items() if not any(letter.isdigit() for letter in name)} for model, count in part["counts"].items()}
    for condition in parts[0]["counts"]:
        counts = [part["counts"][condition] for part in parts]
        if args.task == "ball":
            rates = {name: ratio(f"{name}_hit", f"{name}_visible") for name in filled(counts, "_visible")}
            rates |= {"precision": ratio("all_hit", "given"), "f1": f1("all_hit", "all_visible", "given")}
        else:
            rates = {name: ratio(f"{name}_hit", f"{name}_total") for name in filled(counts, "_total")}
        result["models"][condition] = {"counts": total(counts), "rates": report(counts, setups, rates)}
    if args.task == "ball":
        result["states"] = {setup: total([part["states"] for part, name in zip(parts, setups, strict=True) if name == setup]) for setup in sorted(set(setups))}
        result["miss_runs"] = {model: {side: run_summary([value for part in parts for value in part["lengths"][model][side]]) for side in SIDES} for model in BALL}
    else:
        result["frames"] = {setup: total([part["frames"] for part, name in zip(parts, setups, strict=True) if name == setup]) for setup in sorted(set(setups))}
    args.output.write_text(json.dumps(result, ensure_ascii=False))
    for condition, entry in result["models"].items():
        shown = ("all", "near", "far", "precision", "f1") if args.task == "ball" else ("all", "near", "far", "overlap")
        print(condition, *(f"{name} {100 * entry['rates'][name]['value']:.1f} [{100 * entry['rates'][name]['low']:.1f}, {100 * entry['rates'][name]['high']:.1f}]" for name in shown))


if __name__ == "__main__":
    main()
