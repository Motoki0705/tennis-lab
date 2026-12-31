"""選手の枠が、検出・追跡・選手抽出のどこで失われたかを分ける。

検出は DINO 0.30、追跡は StrongSORT++＋Pose、抽出は「コート内の滞在時間＋軌跡の連結」（#2634 の最後の条件）の保存結果。
正解は今回の補完を含むため、母数は既存の表（元の枠だけ）と異なる。
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from geometry import cameras_of
from labels import player_labels
from score_people import matched

TRACKS = ("outputs/person_tracking/evaluate/tracker_matrix/i964-default-merge-r11-20260930/tracks/"
          "strongsort_pp_pose_merge_off__clipreid_vitb16_market1501")  # fmt: skip
GROUPS = "outputs/player_association/evaluate/recalibration/i964-r14-20261001/dev"
HALF_WIDTH, HALF_LENGTH = 4.115, 16.885  # #2634 のコート領域（シングルス幅、ベースラインの後ろ 5 m まで）


def runs_of(rows: list[tuple]) -> list[dict]:
    """同じ映像・人物・理由が続く区間。"""
    result: list[dict] = []
    for key, person, side, frame, stage, inside in sorted(rows):
        last = result[-1] if result else None
        if last and (last["video"], last["person"], last["stage"], last["last"]) == (key, person, stage, frame - 1):
            last["last"], last["inside"] = frame, last["inside"] + bool(inside)
        else:
            result.append({"video": key, "person": person, "side": side, "stage": stage, "first": frame, "last": frame, "inside": int(bool(inside))})
    for run in result:
        run["frames"] = run["last"] - run["first"] + 1
    return sorted(result, key=lambda run: -run["frames"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mirror", type=Path, required=True)
    parser.add_argument("--hits", type=Path, required=True, help="score_people.py（注釈の枠）の people_labels_hits_dino-saved.npz")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    players, bystanders = player_labels(args.mirror)
    detected = np.load(args.hits)["hits"]
    frames: dict[tuple[str, int], list[int]] = defaultdict(list)
    for index, player in enumerate(players):
        frames[player.key, player.frame].append(index)
    loaded, stages, lost, admitted = {}, [""] * len(players), [], []
    for (key, frame), members in frames.items():
        if key not in loaded:
            video, clip, camera = key.split("+")
            track = np.load(args.mirror / TRACKS / video / clip / f"{camera}.npz")
            group = np.load(args.mirror / GROUPS / video / clip / "old.npz")[camera]
            view = next(view for view in cameras_of(args.mirror, f"{video}/{clip}") if view.camera_id == camera)
            if group.shape != track["observed"].shape:
                raise ValueError(f"{key}: selection and tracks have different shapes")
            loaded[key] = track["boxes"], track["observed"], group, view
        boxes, observed, group, view = loaded[key]
        truth = np.stack([players[index].box for index in members])
        if (key, frame) in bystanders:
            truth = np.concatenate((truth, bystanders[key, frame]))
        tracked = matched(truth, boxes[observed[:, frame], frame]) > 0
        chosen = np.flatnonzero(observed[:, frame] & (group[:, frame] >= 0))
        kept = matched(truth, boxes[chosen, frame]) > 0
        for box in truth[len(members) :][kept[len(members) :]]:
            admitted.append({"video": key, "frame": frame, "box_xyxy": box.round(1).tolist()})
        for position, index in enumerate(members):
            stage = "kept" if kept[position] else "rejected" if tracked[position] else "untracked" if detected[index] else "undetected"
            stages[index] = stage
            if stage != "kept" and not players[index].limbs_only:
                box = players[index].box
                ground, valid = view.backproject_to_plane(np.array([[(box[0] + box[2]) / 2, box[3]]]))
                inside = valid[0] and abs(ground[0, 0]) <= HALF_WIDTH and abs(ground[0, 1]) <= HALF_LENGTH
                lost.append((key, players[index].person, players[index].side, frame, stage, bool(inside)))
    use = [index for index, player in enumerate(players) if not player.limbs_only]
    order = ("kept", "undetected", "untracked", "rejected")
    counts = {side: {stage: sum(stages[index] == stage for index in use if side in ("all", players[index].side)) for stage in order}
              for side in ("all", "near", "far")}  # fmt: skip
    region = {stage: Counter("inside" if row[5] else "outside" for row in lost if row[4] == stage) for stage in order[1:]}
    runs = runs_of(lost)
    args.output.write_text(json.dumps({"counts": counts, "foot_region_of_lost": region, "runs": runs, "admitted_nonplayers": admitted}, ensure_ascii=False, indent=1))
    print(json.dumps(counts), json.dumps(region))
    print("抽出後に残った非選手", len(admitted), admitted[:6])
    for stage in order[1:]:
        for run in [run for run in runs if run["stage"] == stage][:8]:
            print(run)


if __name__ == "__main__":
    main()
