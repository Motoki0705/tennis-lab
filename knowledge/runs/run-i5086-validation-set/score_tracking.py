"""検証セットでの、追跡 4 方式と選手の選び方 4 条件の採点。正解の ID は 3D の選手。

1 コマずつ、追跡が採用した枠と選手の枠を IoU 0.5 以上で一対一に対応させる。
- 選手の数（母数）は、採点する選手の枠（score_detection.py と同じ条件）。
- 対応しない採用枠は、どれかの選手の枠に少しでも重なれば「判定しない」、重ならなければ「非選手」。
- 位置の分からない選手がいるコマ（姿勢を測れない区間が 0.5 秒超）では、非選手を数えず、適合率にも使わない。
IDF1・ID 切替・分断の数え方は #964 の evaluation.py（03c844e0）と同じ。
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment
from score_detection import POSE_GAP, name_of
from summaries import f1, ratio, report, total
from track_players import TRACKERS

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "run-i5086-2d-limits"))
from labels import VISIBLE  # noqa: E402
from score_people import iou  # noqa: E402

NAMES = {"botsort_pose": "BoT-SORT＋Pose", "deep_ocsort_pose": "Deep OC-SORT＋Pose", "strongsort_pp": "StrongSORT++", "strongsort_pp_pose": "StrongSORT++＋Pose"}
CHOICES = {"all_tracks": "選別なし", "image_2d": "画像上の位置・大きさ・観測率", "court_raw_dwell": "コート内の滞在時間", "court_standard": "コート内の滞在時間＋軌跡の連結"}
ADOPTED = "strongsort_pp_pose"


def assign(truth: np.ndarray, found: np.ndarray, limit: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """選手の枠 [P,4] と採用枠 [D,4]。選手ごとの相手（-1 はなし）と、採用枠が選手の枠に少しでも重なるか。"""
    partner = np.full(len(truth), -1)
    if not len(truth) or not len(found):
        return partner, np.zeros(len(found), bool)
    overlap = iou(truth, found)
    allowed = overlap >= limit
    rows, columns = linear_sum_assignment(-np.where(allowed, min(overlap.shape) + 1.0 + overlap, 0.0))
    good = allowed[rows, columns]
    partner[rows[good]] = columns[good]
    return partner, (overlap > 0).any(0)


def match(truth: np.ndarray, known: np.ndarray, boxes: np.ndarray, kept: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """選手 [P,T] ごとの軌跡の行（-1 はなし）と、コマ [T] ごとの非選手・判定しない枠の数。"""
    frames = kept.shape[1]
    partner = np.full((len(truth), frames), -1)
    others, unclear = np.zeros(frames, int), np.zeros(frames, int)
    for frame in range(frames):
        people, rows = np.flatnonzero(known[:, frame]), np.flatnonzero(kept[:, frame])
        found, _ = assign(truth[people, frame], boxes[rows, frame])
        partner[people[found >= 0], frame] = rows[found[found >= 0]]
        rest = np.setdiff1d(np.arange(len(rows)), found)
        if len(rest):
            touched = assign(truth[:, frame][np.isfinite(truth[:, frame, 0])], boxes[rows[rest], frame])[1]
            others[frame], unclear[frame] = int((~touched).sum()), int(touched.sum())
    return partner, others, unclear


def identity_counts(partner: np.ndarray, scored: np.ndarray, tracks: int) -> dict[str, int]:
    """1 カメラの IDTP と、ID 切替・分断の回数。"""
    table = np.zeros((len(partner), tracks), int)
    switches = fragments = 0
    for player, (found, use) in enumerate(zip(partner, scored, strict=True)):
        np.add.at(table[player], found[use & (found >= 0)], 1)
        previous, last, seen, missed = -1, -2, False, False
        for frame in np.flatnonzero(use):
            if frame != last + 1:
                seen = missed = False  # 正解がない間の途切れは、追跡の途切れに数えない
            if found[frame] >= 0:
                switches += previous >= 0 and found[frame] != previous
                fragments += seen and missed
                previous, seen, missed = found[frame], True, False
            elif seen:
                missed = True
            last = frame
    rows, columns = linear_sum_assignment(-table)
    return {"idtp": int(table[rows, columns].sum()), "switches": int(switches), "fragments": int(fragments)}


def grouped(boxes: np.ndarray, group: np.ndarray) -> np.ndarray:
    """連結後の軌跡の枠 [G,T,4]。"""
    return np.where((group >= 0)[..., None], np.take_along_axis(boxes, np.maximum(group, 0)[..., None], 0) if len(boxes) else 0, np.nan)


def clip_counts(args: argparse.Namespace, row: dict) -> dict[str, dict[str, int]]:
    with np.load(args.players / f"{row['clip'].replace('/', '+')}.npz") as file:
        boxes, full, gap, near = (file[name] for name in ("boxes", "full", "gap", "near"))
    area, whole = (np.clip(value[..., 2:] - value[..., :2], 0, None).prod(-1) for value in (boxes, full))
    located = np.isfinite(full).all(-1) & (gap <= POSE_GAP)
    known = located & (area > 0)
    use = known & (area >= VISIBLE * whole)
    counts: dict[str, dict[str, int]] = {}

    def add(condition: str, values: dict[str, int]) -> None:
        here = counts.setdefault(condition, {})
        for name, value in values.items():
            here[name] = here.get(name, 0) + int(value)

    for index, camera in enumerate(row["cameras"]):
        truth, scored, complete = boxes[:, index].astype(float), use[:, index], located[:, index].all(0)
        for method in TRACKERS:
            with np.load(args.tracks / method / f"{name_of(row, camera)}.npz") as file:
                data = {name: file[name] for name in file.files}
            group = data["group"]
            joined = grouped(data["boxes"], group) if len(group) else np.zeros((0, scored.shape[1], 4))
            for label, found, kept in (("", data["boxes"], data["court_standard"]), (" linked", joined, group >= 0)):
                partner, others, unclear = match(truth, known[:, index], found, kept)
                hit = scored & (partner >= 0)
                values = {**identity_counts(partner, scored, len(found)), "kept": hit.sum(), "players": scored.sum(),
                          "others": others[complete].sum(), "unclear": unclear.sum() + others[~complete].sum()}  # fmt: skip
                values["given"] = values["kept"] + values["others"]
                add(method + label, values)
                for side in ("near", "far"):
                    part = scored & (near[:, index, None] == (side == "near"))
                    add(f"{method}{label} {side}", {**identity_counts(partner, part, len(found)), "kept": (part & hit).sum(), "players": part.sum(), "given": (part & hit).sum()})
            if method == ADOPTED:
                for choice in CHOICES:
                    partner, others, unclear = match(truth, known[:, index], data["boxes"], data[choice])
                    hit = scored & (partner >= 0)
                    add(f"select {choice}", {"kept": hit.sum(), "players": scored.sum(), "kept_complete": hit[:, complete].sum(), "others": others[complete].sum(),
                                             "unclear": unclear.sum() + others[~complete].sum(), "chosen": data[choice].sum()})  # fmt: skip
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path(__file__).with_name("validation_set.json"))
    for name in ("players", "tracks", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    clips = json.loads(args.manifest.read_text())["clips"]
    with ProcessPoolExecutor(6) as pool:
        parts = list(pool.map(partial(clip_counts, args), clips))
    setups = [row["setup"] for row in clips]
    result: dict[str, Any] = {"clips": {row["clip"]: part for row, part in zip(clips, parts, strict=True)}, "conditions": {}}
    for condition in parts[0]:
        counts = [part[condition] for part in parts]
        if condition.startswith("select"):
            rates = {"precision": ratio("kept_complete", "kept_complete", "others"), "recall": ratio("kept", "players")}
        else:
            rates = {"idf1": f1("idtp", "players", "given"), "recall": ratio("kept", "players")}
        entry = {"counts": total(counts), "rates": report(counts, setups, rates)}
        entry["by_setup"] = {setup: total([count for count, name in zip(counts, setups, strict=True) if name == setup]) for setup in sorted(set(setups))}
        result["conditions"][condition] = entry
        print(condition, *(f"{name} {100 * value['value']:.2f} [{100 * value['low']:.2f}, {100 * value['high']:.2f}]" for name, value in entry["rates"].items()), entry["counts"])
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
