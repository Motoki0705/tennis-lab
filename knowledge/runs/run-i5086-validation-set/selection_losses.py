"""「コート内の滞在時間＋軌跡の連結」で、軌跡はあるのに外れた選手の枠が、どの規則で外れたかを数える。

連結の規則（src/tasks/person_tracking/court_linking.py）は、軌跡を 1 秒超の空きと足元の跳び（0.25 秒の窓で 3 m）で切り、近い断片をつなぎ、
コート内にいたコマが 25% 以上の組だけを、多い順に 6 つまで残す。つなぐ相手が曖昧な 1 秒未満の断片は捨てる。

  short_track   軌跡の全体でも 25% に届かない（連結なしの選び方でも外れる）
  after_gap     1 秒超の空きで切られた断片が、どこにもつながらず 25% に届かない
  after_jump    足元の跳びで切られた断片が、同じく 25% に届かない
  ambiguous     つなぐ相手が曖昧な、1 秒未満の断片
  cap           7 番目以降
保存済みの採用マスクと、ここで計算し直したマスクが一致することを、映像ごとに確かめる。

variants は、跳びで切る処理（no_jump_cut）と、つなぐ処理（no_links）を片方ずつ止めたときの件数。数え方は score_tracking.py と同じ。
cuts は、前後が同じ選手だった切断のそばで、追跡の枠と正解の枠の下端がどれだけ動いたか。
"""

from __future__ import annotations

import argparse
import json
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from failures import OVERLAP, shares
from player_truth import sources
from score_detection import POSE_GAP, name_of
from score_tracking import ADOPTED, match
from summaries import total
from track_players import LINKING, SIZE, camera_tracks

import src.tasks.person_tracking.court_linking as court_linking
from src.tasks.person_tracking.archive import load_features
from src.tasks.person_tracking.court_linking import (
    exclusive_region,
    select_linked_candidates,
)
from src.tasks.player_association.association.associate import CameraTracks
from src.tasks.player_association.geometry.footpoints import (
    FootpointConfig,
    ground_footpoints,
)

VARIANTS = ("no_jump_cut", "no_links")
REASONS = ("short_track", "after_gap", "after_jump", "ambiguous", "cap")


def without(part: str, tracks: CameraTracks, fps: float) -> np.ndarray:
    """跳びで切る処理か、つなぐ処理を止めて選び直した採用マスク。"""
    if part == "no_links":
        return select_linked_candidates(tracks, fps, LINKING, FootpointConfig(), link_fragments=False)[0]
    original = court_linking.switch_candidates
    court_linking.switch_candidates = lambda *_: []
    try:
        return select_linked_candidates(tracks, fps, LINKING, FootpointConfig())[0]
    finally:
        court_linking.switch_candidates = original


def moves(bottoms: np.ndarray, observed: np.ndarray, truth: np.ndarray, frame: int) -> list[float]:
    """切断の前後 15 コマで、追跡の枠と正解の枠の下端が動いた幅（画素）。"""
    around = np.arange(max(0, frame - 15), min(len(observed), frame + 16))
    return [float(np.ptp(bottoms[around[observed[around]]])), float(np.nanmax(truth[around]) - np.nanmin(truth[around]))]


def jumps(fragments: list[dict], partner: np.ndarray, limit: float) -> tuple[dict[str, int], list[tuple[int, int, int]]]:
    """足元の跳びで切った箇所のうち、前後 0.5 秒以内に対応した選手が同じ・違う・分からないものの数（選手に一度も対応しない軌跡は数えない）と、同じ選手を切った（軌跡の行, 選手, コマ）。"""
    counts, same = {"cut_same_player": 0, "cut_other_player": 0, "cut_unknown": 0}, []
    for row in {fragment["row"] for fragment in fragments}:
        owner = np.where((partner == row).any(0), (partner == row).argmax(0), -1)
        mine = sorted((fragment for fragment in fragments if fragment["row"] == row), key=lambda fragment: fragment["start"])
        for a, b in zip(mine, mine[1:], strict=False):
            if b["start"] - (a["end"] - 1) > limit:
                continue
            before, after = owner[max(a["start"], a["end"] - 30) : a["end"]], owner[b["start"] : min(b["end"], b["start"] + 30)]
            before, after = before[before >= 0], after[after >= 0]
            if not len(before) and not len(after) and (owner < 0).all():
                continue
            kind = "unknown" if not len(before) or not len(after) else "same_player" if before[-1] == after[0] else "other_player"
            counts[f"cut_{kind}"] += 1
            if kind == "same_player":
                same.append((row, int(before[-1]), b["start"]))
    return counts, same


def video_losses(args: argparse.Namespace, job: tuple[dict, int]) -> tuple[dict[str, int], list[dict], dict[str, dict[str, int]]]:
    row, index = job
    name = name_of(row, row["cameras"][index])
    with np.load(args.players / f"{row['clip'].replace('/', '+')}.npz") as file:
        boxes, full, gap, near = (file[key] for key in ("boxes", "full", "gap", "near"))
    area, whole = (np.clip(value[:, index, :, 2:] - value[:, index, :, :2], 0, None).prod(-1) for value in (boxes, full))
    known = np.isfinite(full[:, index]).all(-1) & (gap[:, index] <= POSE_GAP) & (area > 0)
    use, truth = known & (area >= 0.5 * whole), boxes[:, index].astype(float)
    with np.load(args.tracks / ADOPTED / f"{name}.npz") as file:
        data = {key: file[key] for key in ("ids", "boxes", "origins", "all_tracks", "court_standard")}
    frames, _ = load_features(args.features / f"{name}.npz")
    view = sources(args.matches, args.reconstruction, row["clip"], row["num_frames"])[2][index]
    tracks = camera_tracks(data["ids"], data["boxes"], data["origins"], frames, view)
    selected, diagnostic = select_linked_candidates(tracks, row["fps"], LINKING, FootpointConfig())
    if not np.array_equal(selected, data["court_standard"]):
        raise ValueError(f"{name}: the selection is not reproduced")
    points, valid = ground_footpoints(tracks.boxes_xyxy, tracks.observed, view.camera, SIZE[1], FootpointConfig())
    long_enough = (valid & exclusive_region(points, LINKING, core=True)).sum(1) >= diagnostic["required_frames"]
    reason_of = {fragment: group["reason"] for group in diagnostic["groups"] for fragment in group["fragments"]}
    label = np.full(selected.shape, -1)
    for number, fragment in enumerate(diagnostic["fragments"]):
        at = np.arange(fragment["start"], fragment["end"])
        at = at[tracks.observed[fragment["row"], at]]
        if fragment["excluded_short_ambiguous"]:
            reason = "ambiguous"
        elif reason_of[number] == "selected":
            continue
        elif reason_of[number] == "candidate_cap":
            reason = "cap"
        elif not long_enough[fragment["row"]]:
            reason = "short_track"
        else:  # 断片の前後のどちらかが 1 秒以内で続いていれば、足元の跳びで切られている
            seen = np.flatnonzero(tracks.observed[fragment["row"]])
            before, after = seen[seen < fragment["start"]], seen[seen >= fragment["end"]]
            limit = LINKING.max_gap_s * row["fps"]
            jump = (len(before) and fragment["start"] - before[-1] <= limit) or (len(after) and after[0] - (fragment["end"] - 1) <= limit)
            reason = "after_jump" if jump else "after_gap"
        label[fragment["row"], at] = REASONS.index(reason)
    partner = match(truth, known, data["boxes"], data["all_tracks"])[0]
    people, at = np.nonzero(use & (partner >= 0))
    found = label[partner[people, at], at]
    close = near[people, index]
    counts = {f"{reason}_{side}": int((found[close == (side == "near")] == number).sum()) for number, reason in enumerate(REASONS) for side in ("near", "far")}
    cut_counts, same = jumps(diagnostic["fragments"], partner, LINKING.max_gap_s * row["fps"])
    overlap = shares(truth, known)
    cuts = [{"video": name, "frame": frame, "side": "near" if near[player, index] else "far", "overlap": round(float(overlap[player, frame]), 2),
             "track_and_truth_bottom_px": [round(value, 1) for value in moves(data["boxes"][track, :, 3], tracks.observed[track], truth[player, :, 3], frame)]} for track, player, frame in same]  # fmt: skip
    complete = (np.isfinite(full[:, index]).all(-1) & (gap[:, index] <= POSE_GAP)).all(0)
    variants = {}
    for part in VARIANTS:
        found, others, _ = match(truth, known, data["boxes"], without(part, tracks, row["fps"]))
        hit = use & (found >= 0)
        variants[part] = {"kept": int(hit.sum()), "players": int(use.sum()), "kept_complete": int(hit[:, complete].sum()), "others": int(others[complete].sum())}
    return {**counts, **cut_counts, "fragments": len(diagnostic["fragments"]), "tracks": len(data["ids"]), "links": len(diagnostic["links"])}, cuts, variants


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path(__file__).with_name("validation_set.json"))
    for name in ("matches", "reconstruction", "players", "features", "tracks", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    clips = json.loads(args.manifest.read_text())["clips"]
    jobs = [(row, index) for row in clips for index in range(len(row["cameras"]))]
    with Pool(6, maxtasksperchild=8) as pool:
        found = pool.map(partial(video_losses, args), jobs, chunksize=1)
    parts, cuts = [part for part, _, _ in found], [cut for _, here, _ in found for cut in here]
    result = {"all": total(parts), **{setup: total([part for part, job in zip(parts, jobs, strict=True) if job[0]["setup"] == setup]) for setup in ("S1", "S2", "S3", "S4")},
              "videos": {name_of(row, row["cameras"][index]): part for part, (row, index) in zip(parts, jobs, strict=True)}}  # fmt: skip
    clips_of = {row["clip"]: [variants for (_, _, variants), job in zip(found, jobs, strict=True) if job[0]["clip"] == row["clip"]] for row in clips}
    result["clips"] = {clip: {f"select {part}": total([variant[part] for variant in variants]) for part in VARIANTS} for clip, variants in clips_of.items()}
    result["variants"] = {part: total([variant[part] for _, _, variant in found]) for part in VARIANTS}
    bottoms = np.array([cut["track_and_truth_bottom_px"] for cut in cuts])
    result["cuts"] = {"same_player": len(cuts), "far": sum(cut["side"] == "far" for cut in cuts), "players_overlap": sum(cut["overlap"] >= OVERLAP for cut in cuts),
                      "median_track_bottom_move_px": float(np.median(bottoms[:, 0])), "median_truth_bottom_move_px": float(np.median(bottoms[:, 1]))}  # fmt: skip
    args.output.write_text(json.dumps(result))
    print(json.dumps({key: value for key, value in result.items() if key not in ("videos", "clips")}, indent=1))


if __name__ == "__main__":
    main()
