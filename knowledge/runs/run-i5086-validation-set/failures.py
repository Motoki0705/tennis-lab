"""StrongSORT++＋Pose と「コート内の滞在時間＋軌跡の連結」で、選手の枠がどの段階で失われ、ID がどこで変わったかを調べる。

段階（採点する選手の枠ごと。対応は全て IoU 0.5 以上の一対一）:
  kept 採用された / undetected DINO（0.30 以上）の枠がない / untracked 枠はあるが、どの軌跡にも入っていない / rejected 軌跡はあるが、選別で外れた
ID の変化と途切れは、表と同じ連結前の軌跡（選別後）で、同じ選手の採点するコマを順に見て数える。
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
from player_truth import sources
from score_detection import POSE_GAP, SCORE, name_of
from score_tracking import ADOPTED, grouped, match
from summaries import total
from track_players import LINKING, without_lens

from src.tasks.person_tracking.court_linking import exclusive_region

STAGES = ("kept", "undetected", "untracked", "rejected")
OVERLAP = 0.10
LISTED = 15  # ID が変わらない途切れは、このコマ数以上だけを一覧に残す


def padded(offsets: np.ndarray, boxes: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """検出を [K,T,4] と、しきい値以上の印 [K,T] に並べる。"""
    count = np.diff(offsets)
    frames = np.repeat(np.arange(len(count)), count)
    order = np.arange(len(boxes)) - offsets[frames]
    table, strong = np.zeros((int(count.max(initial=0)), len(count), 4)), np.zeros((int(count.max(initial=0)), len(count)), bool)
    table[order, frames], strong[order, frames] = boxes, scores >= SCORE
    return table, strong


def shares(boxes: np.ndarray, known: np.ndarray) -> np.ndarray:
    """選手の枠 [P,T,4] が、ほかの選手の枠に隠れうる割合の最大 [P,T]。"""
    area = np.clip(boxes[..., 2:] - boxes[..., :2], 0, None).prod(-1)
    result = np.zeros(known.shape)
    for a in range(len(boxes)):
        for b in range(len(boxes)):
            if a != b:
                shared = np.clip(np.minimum(boxes[a, :, 2:], boxes[b, :, 2:]) - np.maximum(boxes[a, :, :2], boxes[b, :, :2]), 0, None).prod(-1)
                result[a] = np.fmax(result[a], np.where(known[a] & known[b], shared / np.maximum(area[a], 1e-6), 0))
    return result


def changes(partner: np.ndarray, scored: np.ndarray, seen: np.ndarray, overlap: np.ndarray) -> list[dict[str, Any]]:
    """1 人の軌跡 [T] の、ID の変化と、採点するコマでの途切れ。"""
    result, last = [], -1
    for frame in np.flatnonzero(scored & (partner >= 0)):
        if last >= 0:
            between = np.arange(last + 1, frame)
            inside = between[scored[between]]
            if partner[frame] != partner[last] or len(inside):
                around = slice(max(0, last - 15), frame + 15)
                result.append({"last_frame": int(last), "next_frame": int(frame), "id_changed": bool(partner[frame] != partner[last]), "scored_between": len(inside),
                               "detector_missed": int((~seen[inside]).sum()), "not_scored_between": int(len(between) - len(inside)), "max_overlap": round(float(overlap[around].max()), 2)})  # fmt: skip
        last = frame
    return result


def origin(partner: np.ndarray, player: int, last: int, frame: int) -> str:
    """変わった後の ID が、それまでに誰のものだったか（other 別の選手 / own 本人の以前の ID / fresh 新しい ID）。"""
    track = partner[player, frame]
    before = partner[:, : last + 1] == track
    return "other" if np.delete(before, player, 0).any() else "own" if before[player].any() else "fresh"


def clip_failures(args: argparse.Namespace, row: dict) -> dict[str, Any]:
    with np.load(args.players / f"{row['clip'].replace('/', '+')}.npz") as file:
        boxes, full, gap, near = (file[name] for name in ("boxes", "full", "gap", "near"))
    area, whole = (np.clip(value[..., 2:] - value[..., :2], 0, None).prod(-1) for value in (boxes, full))
    known = np.isfinite(full).all(-1) & (gap <= POSE_GAP) & (area > 0)
    use = known & (area >= 0.5 * whole)
    views = sources(args.matches, args.reconstruction, row["clip"], row["num_frames"])[2]
    counts: dict[str, int] = {}
    cases = []
    for index, camera in enumerate(row["cameras"]):
        name = name_of(row, camera)
        truth, here, scored = boxes[:, index].astype(float), known[:, index], use[:, index]
        with np.load(args.tracks / ADOPTED / f"{name}.npz") as file:
            data = {key: file[key] for key in ("boxes", "group", "all_tracks", "court_standard")}
        with np.load(args.people / "dino-swinl_every1_trt16" / f"{name}.npz") as file:
            found, strong = padded(file["offsets"], file["boxes"], file["scores"])
        joined = grouped(data["boxes"], data["group"]) if len(data["group"]) else np.zeros((0, scored.shape[1], 4))
        final = match(truth, here, joined, data["group"] >= 0)[0] >= 0
        tracked = match(truth, here, data["boxes"], data["all_tracks"])[0] >= 0
        seen = match(truth, here, found, strong)[0] >= 0
        stage = np.select([final, ~seen & ~tracked, ~tracked], STAGES[:3], STAGES[3])
        feet, valid = views[index].camera.backproject_to_plane(np.stack([(flat := without_lens(truth.astype(np.float32), here, views[index]))[..., [0, 2]].mean(-1), flat[..., 3]], -1).reshape(-1, 2).astype(float))
        inside = (valid & exclusive_region(feet[:, None, :2], LINKING, core=True)[:, 0]).reshape(here.shape)
        for player in range(len(truth)):
            side = "near" if near[player, index] else "far"
            for label in STAGES:
                hit = scored[player] & (stage[player] == label)
                for key, value in ((f"{label}_{side}", hit.sum()), (f"{label}_inside", (hit & inside[player]).sum())):
                    counts[key] = counts.get(key, 0) + int(value)
        partner = match(truth, here, data["boxes"], data["court_standard"])[0]
        overlap = shares(truth, here)
        for player in range(len(truth)):
            for case in changes(partner[player], scored[player], seen[player], overlap[player]):
                if case["id_changed"]:
                    case["new_id"] = origin(partner, player, case["last_frame"], case["next_frame"])
                cases.append({"video": name, "setup": row["setup"], "player": player, "side": "near" if near[player, index] else "far", **case})
    return {"counts": counts, "cases": cases}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path(__file__).with_name("validation_set.json"))
    for name in ("matches", "reconstruction", "players", "people", "tracks", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    clips = json.loads(args.manifest.read_text())["clips"]
    with ProcessPoolExecutor(6) as pool:
        parts = list(pool.map(partial(clip_failures, args), clips))
    cases = [case for part in parts for case in part["cases"]]

    def summary(group: list[dict]) -> dict[str, int]:
        return {"cases": len(group), "far": sum(case["side"] == "far" for case in group), "with_detector_miss": sum(case["detector_missed"] > 0 for case in group),
                "mostly_detector_miss": sum(case["detector_missed"] > case["scored_between"] / 2 for case in group), "players_overlap": sum(case["max_overlap"] >= OVERLAP for case in group)}  # fmt: skip

    setups = sorted({row["setup"] for row in clips})
    result = {"stages": {"all": total([part["counts"] for part in parts]),
                         **{setup: total([part["counts"] for part, row in zip(parts, clips, strict=True) if row["setup"] == setup]) for setup in setups}},
              "id_changes": summary([case for case in cases if case["id_changed"]]), "breaks": summary([case for case in cases if case["scored_between"]]), "cases": cases}  # fmt: skip
    breaks = [case["scored_between"] for case in cases if case["scored_between"]]
    result["id_changes"] |= {f"new_id_{kind}": sum(case.get("new_id") == kind for case in cases) for kind in ("other", "own", "fresh")}
    result["breaks"] |= {"median_frames": float(np.median(breaks)), "p90_frames": float(np.percentile(breaks, 90)), "max_frames": max(breaks), "frames": sum(breaks),
                         "detector_missed_frames": sum(case["detector_missed"] for case in cases if case["scored_between"])}  # fmt: skip
    result["cases"] = [case for case in cases if case["id_changed"] or case["scored_between"] >= LISTED]  # 集計は全件、一覧は長いものだけ
    args.output.write_text(json.dumps(result, ensure_ascii=False))
    print(json.dumps({key: value for key, value in result.items() if key != "cases"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
