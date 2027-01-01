"""4 モデルがそろって見逃した選手の枠を数え、無作為に選んだ例を並べる（正解の枠が正しいかを目で見るため）。

緑が正解の枠、赤が DINO（信頼度 0.30 以上）の枠。画像には人が写るため記録には入れない。
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import cv2
import numpy as np
from failures import OVERLAP, shares
from score_detection import IOU, PEOPLE, POSE_GAP, SCORE, name_of

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "run-i5086-2d-limits"))
from labels import VISIBLE  # noqa: E402
from score_people import matched  # noqa: E402

SAMPLE, COLUMNS, TILE = 40, 8, 200


def misses(args: argparse.Namespace, row: dict) -> tuple[dict[str, int], list[dict]]:
    with np.load(args.players / f"{row['clip'].replace('/', '+')}.npz") as file:
        boxes, full, gap, near = (file[name] for name in ("boxes", "full", "gap", "near"))
    area, whole = (np.clip(value[..., 2:] - value[..., :2], 0, None).prod(-1) for value in (boxes, full))
    known = np.isfinite(full).all(-1) & (gap <= POSE_GAP) & (area > 0)
    use = known & (area >= VISIBLE * whole)
    counts, rows = {}, []
    for index, camera in enumerate(row["cameras"]):
        here, scored = boxes[:, index], use[:, index]
        hits = {}
        for model in PEOPLE:
            with np.load(args.people / f"{model}_every1_trt16" / f"{name_of(row, camera)}.npz") as file:
                offsets, found, scores = file["offsets"], file["boxes"], file["scores"]
            hits[model] = np.zeros(scored.shape, bool)
            for frame in np.flatnonzero(scored.any(0)):
                present, span = np.flatnonzero(known[:, index, frame]), slice(offsets[frame], offsets[frame + 1])
                hits[model][present, frame] = matched(here[present, frame], found[span][scores[span] >= SCORE], IOU) > 0
        overlap = shares(here.astype(float), known[:, index])
        for side in ("near", "far"):
            part = scored & (near[:, index, None] == (side == "near"))
            every = part & ~np.any(list(hits.values()), 0)
            for name, mask in (("all_models", every), *((model, part & ~hit) for model, hit in hits.items())):
                for suffix, use_mask in (("", mask), ("_overlap", mask & (overlap >= OVERLAP)), ("_measured", mask & (gap[:, index] == 0))):
                    counts[f"{side}_{name}{suffix}"] = counts.get(f"{side}_{name}{suffix}", 0) + int(use_mask.sum())
            rows += [{"clip": row["clip"], "name": name_of(row, camera), "camera": camera, "frame": int(frame), "box": here[player, frame].tolist(), "side": side,
                      "overlap": round(float(overlap[player, frame]), 2), "gap": int(gap[player, index, frame])} for player, frame in np.argwhere(every)]  # fmt: skip
    return counts, rows


def tile(args: argparse.Namespace, case: dict) -> np.ndarray:
    match, clip = case["clip"].split("/")
    capture = cv2.VideoCapture(str(args.matches / match / "clips" / clip / "media" / f"{case['camera']}.mp4"))
    capture.set(cv2.CAP_PROP_POS_FRAMES, case["frame"])
    image = capture.read()[1]
    left, top, right, bottom = case["box"]
    half = max(60.0, 0.9 * max(right - left, bottom - top))
    origin = np.array([(left + right) / 2 - half, (top + bottom) / 2 - half])
    scale = TILE / (2 * half)
    result = cv2.warpAffine(image, np.array([[scale, 0, -scale * origin[0]], [0, scale, -scale * origin[1]]]), (TILE, TILE), flags=cv2.INTER_LINEAR)
    with np.load(args.people / "dino-swinl_every1_trt16" / f"{case['name']}.npz") as file:
        span = slice(file["offsets"][case["frame"]], file["offsets"][case["frame"] + 1])
        others = file["boxes"][span][file["scores"][span] >= SCORE]
    for box, color in [(box, (0, 0, 255)) for box in others] + [(np.array(case["box"]), (0, 255, 0))]:
        corners = ((np.asarray(box).reshape(2, 2) - origin) * scale).round().astype(int)
        cv2.rectangle(result, tuple(map(int, corners[0])), tuple(map(int, corners[1])), color, 1)
    cv2.putText(result, f"{case['name'][6:9]}/{case['clip'][-3:]} {case['camera']} f{case['frame']} {case['side'][0]}", (2, 12), 0, 0.4, (0, 255, 255), 1)
    cv2.putText(result, f"ov{case['overlap']} gap{case['gap']}", (2, TILE - 5), 0, 0.4, (0, 255, 255), 1)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path(__file__).with_name("validation_set.json"))
    for name in ("matches", "players", "people", "output", "sheet"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    clips = json.loads(args.manifest.read_text())["clips"]
    with ProcessPoolExecutor(6) as pool:
        parts = list(pool.map(partial(misses, args), clips))
    counts = {name: sum(part[0][name] for part in parts) for name in parts[0][0]}
    args.output.write_text(json.dumps(counts, indent=1))
    print(json.dumps(counts))
    cases = [case for part in parts for case in part[1]]
    picks = [cases[index] for index in sorted(np.random.default_rng(5086).permutation(len(cases))[:SAMPLE])]
    tiles = [tile(args, case) for case in picks]
    cv2.imwrite(str(args.sheet), np.vstack([np.hstack(tiles[start : start + COLUMNS]) for start in range(0, SAMPLE, COLUMNS)]))


if __name__ == "__main__":
    main()
