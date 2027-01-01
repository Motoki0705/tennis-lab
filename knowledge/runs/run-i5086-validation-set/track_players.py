"""4 つの追跡方式と、選手の選び方 4 条件を、保存した特徴（person_features.py）の上で動かす。CPU だけを使う。

BoT-SORT＋Pose と Deep OC-SORT＋Pose は main から消えているので、比較に使われた commit 03c844e0 の実装をそのまま取り出す。
StrongSORT++ は main の実装（StrongSORT＋AFLink）。どの方式も、同じ検出・姿勢・CLIP-ReID の特徴を受け取る。
選手の選別は、#4891 の試合ごとの校正で足元をコートへ投影して行う。レンズの歪みが残る映像は、足元の点から歪みを除いてから使う。

--check は、#964 が保存した特徴で追跡し、保存済みの ID と完全に一致することを確かめる。
"""

from __future__ import annotations

import argparse
import importlib
import json
import subprocess
import sys
from collections.abc import Callable
from functools import partial
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np
from player_truth import View, sources

from src.tasks.person_tracking.archive import load_features
from src.tasks.person_tracking.contracts import DetectionFeatures
from src.tasks.person_tracking.court_linking import (
    LinkingConfig,
    exclusive_region,
    select_linked_candidates,
)
from src.tasks.person_tracking.linked_timeline import linked_timeline
from src.tasks.person_tracking.strongsort import StrongSort, StrongSortConfig
from src.tasks.person_tracking.strongsort_offline import AFLink
from src.tasks.player_association.appearance.sampling import (
    CropSamplingConfig,
    TrackAppearance,
    sample_tracks,
)
from src.tasks.player_association.association.associate import CameraTracks
from src.tasks.player_association.geometry.footpoints import (
    FootpointConfig,
    ground_footpoints,
)

OLD = "03c844e0"
TRACKERS = ("botsort_pose", "deep_ocsort_pose", "strongsort_pp", "strongsort_pp_pose")
SIZE = (1920, 1080)
LINKING = LinkingConfig()
IMAGE_HEIGHT_SCALE = 0.15  # run-i2634 の「画像上の選別」と同じ


def extract_old(target: Path) -> None:
    """03c844e0 の追跡器を old_person_tracking という名前のパッケージとして書き出す。"""
    package = target / "old_person_tracking"
    if package.exists():
        return
    prefix = "src/tasks/person_tracking"
    listed = subprocess.check_output(["git", "ls-tree", "-r", "--name-only", OLD, prefix], text=True, cwd=Path(__file__).parents[3]).split()
    wanted = [name for name in listed if name.endswith(".py") and ("vendor" in name or Path(name).stem in ("contracts", "pose_distance", "botsort_pose", "deep_ocsort_pose"))]
    for name in wanted:
        text = subprocess.check_output(["git", "show", f"{OLD}:{name}"], text=True, cwd=Path(__file__).parents[3])
        path = package / Path(name).relative_to(prefix)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text.replace("src.tasks.person_tracking", "old_person_tracking"))
    (package / "__init__.py").touch()


def tracker(method: str, fps: float, old: Path) -> Callable[[DetectionFeatures], Any]:
    if method.startswith("strongsort"):
        return StrongSort(StrongSortConfig(pose_weight=0.15 if method.endswith("pose") else 0.0)).update
    if str(old) not in sys.path:
        sys.path.insert(0, str(old))
    module = importlib.import_module(f"old_person_tracking.{method}")
    contract = importlib.import_module("old_person_tracking.contracts").DetectionFeatures
    made = module.BotSortPose(fps, module.BotSortPoseConfig()) if method == "botsort_pose" else module.DeepOCSortPose(fps, module.DeepOCSortPoseConfig())
    return lambda item: made.update(contract(item.frame, item.rows, item.boxes, item.scores, item.poses, item.embeddings, item.appearance_valid))


def follow(frames: list[DetectionFeatures], method: str, fps: float, old: Path, aflink: AFLink) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """追跡 ID [P]、枠 [P,T,4]、元の検出の行番号 [P,T]（なければ -1）。"""
    update = tracker(method, fps, old)
    found = [update(frame) for frame in frames]
    ids = np.unique(np.concatenate([item.track_ids for item in found]))
    boxes, origins = np.zeros((len(ids), len(frames), 4), np.float32), np.full((len(ids), len(frames)), -1, np.int64)
    for frame, item in zip(frames, found, strict=True):
        place = {int(row): index for index, row in enumerate(frame.rows)}
        for row, identity in zip(item.detection_rows, item.track_ids, strict=True):
            track = int(np.searchsorted(ids, identity))
            boxes[track, frame.frame], origins[track, frame.frame] = frame.boxes[place[int(row)]], row
    if method.startswith("strongsort"):  # StrongSORT++ = StrongSORT + AFLink（main の track_sequence と同じまとめ方）
        roots, _ = aflink.links(boxes, origins >= 0)
        groups = sorted(set(roots.values()))
        joined, rows = np.zeros((len(groups), *boxes.shape[1:]), np.float32), np.full((len(groups), len(frames)), -1, np.int64)
        for source, root in roots.items():
            at = origins[source] >= 0
            if (rows[groups.index(root), at] >= 0).any():
                raise ValueError("AFLink joined overlapping tracks")
            joined[groups.index(root), at], rows[groups.index(root), at] = boxes[source, at], origins[source, at]
        ids, boxes, origins = ids[groups], joined, rows
    return ids, boxes, origins


def without_lens(boxes: np.ndarray, observed: np.ndarray, view: View) -> np.ndarray:
    """枠の下辺の中央が、歪みのない絵の位置に来るように、枠を平行移動する。"""
    if view.lens is None:
        return boxes
    here = boxes[observed].astype(float)
    feet = np.stack([(here[:, 0] + here[:, 2]) / 2, here[:, 3]], 1)
    ideal, lens = view.lens.ideal(feet), view.lens.pinhole.intrinsic
    flat = (ideal - lens[:2, 2]) / lens[0, 0] * view.picture[0, 0] + view.picture[:2, 2]
    if not np.isfinite(flat).all():
        raise ValueError(f"{view.camera.camera_id}: a foot lies beyond the lens")
    result = boxes.copy()
    result[observed] = (here + np.tile(flat - feet, 2)).astype(np.float32)
    return result


def best(ids: np.ndarray, dwell: np.ndarray, scores: np.ndarray, config: LinkingConfig, frames: int) -> np.ndarray:
    enough = np.flatnonzero(dwell >= config.min_presence_fraction * frames)
    return enough[np.lexsort((ids[enough], -scores[enough]))[: config.max_candidates]]


def camera_tracks(ids: np.ndarray, boxes: np.ndarray, origins: np.ndarray, frames: list[DetectionFeatures], view: View) -> CameraTracks:
    """連結と選別に渡す軌跡。足元はレンズの歪みを除いた位置、外観は元の枠から標本した特徴。"""
    observed = origins >= 0
    vectors = np.concatenate([frame.embeddings for frame in frames])
    usable = np.concatenate([frame.appearance_valid for frame in frames])
    place = np.full(int(max((int(frame.rows.max()) for frame in frames if len(frame.rows)), default=-1)) + 2, -1)
    place[np.concatenate([frame.rows for frame in frames])] = np.arange(len(vectors))
    appearance = []
    for row, sample in enumerate(sample_tracks(boxes, observed, SIZE, CropSamplingConfig())):
        rows = place[origins[row, sample.frames]]
        kept = usable[rows]
        appearance.append(TrackAppearance(sample.frames[kept], vectors[rows[kept]] if kept.any() else np.empty((0, 0), np.float32)))
    return CameraTracks(view.camera, SIZE, ids, without_lens(boxes, observed, view), observed, tuple(appearance))


def select(ids: np.ndarray, boxes: np.ndarray, origins: np.ndarray, frames: list[DetectionFeatures], view: View, fps: float,
           config: LinkingConfig = LINKING) -> dict[str, np.ndarray]:  # fmt: skip
    """選び方ごとの採用マスク [P,T] と、連結後の軌跡の元の行 group [G,T]。数え方は run-i2634 の selection.py と同じ。"""
    observed, count = origins >= 0, origins.shape[1]
    masks = {"all_tracks": observed.copy()}
    dwell, scores = observed.sum(1), np.zeros(len(ids))
    for row in np.flatnonzero(dwell >= config.min_presence_fraction * count):
        here = boxes[row, observed[row]].astype(float)
        central = np.clip(1 - abs(2 * np.median((here[:, 0] + here[:, 2]) / 2) / SIZE[0] - 1), 0, 1)
        tall = np.clip(np.median(here[:, 3] - here[:, 1]) / (IMAGE_HEIGHT_SCALE * SIZE[1]), 0, 1)
        scores[row] = dwell[row] * (0.5 + 0.5 * central) * (0.5 + 0.5 * tall)
    flat = without_lens(boxes, observed, view)
    points, valid = ground_footpoints(flat, observed, view.camera, SIZE[1], FootpointConfig())
    stay = (valid & exclusive_region(points, config, core=True)).sum(1)
    for name, chosen in (("image_2d", best(ids, dwell, scores, config, count)), ("court_raw_dwell", best(ids, stay, stay.astype(float), config, count))):
        masks[name] = np.zeros_like(observed)
        masks[name][chosen] = observed[chosen]
    tracks = camera_tracks(ids, boxes, origins, frames, view)
    masks["court_standard"], diagnostic = select_linked_candidates(tracks, fps, config, FootpointConfig())
    return {**masks, "group": linked_timeline(tracks, diagnostic)[1]}


def run(args: argparse.Namespace, job: tuple[dict, int]) -> str:
    row, index = job
    camera = row["cameras"][index]
    name = f"{row['clip'].replace('/', '+')}+{camera}"
    frames, _ = load_features(args.features / f"{name}.npz")
    view = sources(args.matches, args.reconstruction, row["clip"], row["num_frames"])[2][index]
    aflink, lines = AFLink(args.aflink), []
    for method in TRACKERS:
        target = args.output / method / f"{name}.npz"
        if target.exists():
            continue
        ids, boxes, origins = follow(frames, method, row["fps"], args.output / "old", aflink)
        chosen = select(ids, boxes, origins, frames, view, row["fps"])
        target.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(target.with_suffix(".part.npz"), ids=ids, boxes=boxes, origins=origins, **chosen)
        target.with_suffix(".part.npz").rename(target)
        lines.append(f"{method} {len(ids)}")
    return f"{name}: {', '.join(lines)}"


def check(args: argparse.Namespace) -> None:
    """#964 の保存済みの特徴と軌跡で、4 方式の ID・枠・元の検出が一致するかを確かめる。"""
    places = {"botsort_pose": ("i964-matrix-r8-20260930", "botsort_pose"), "deep_ocsort_pose": ("i964-matrix-r8-20260930", "deep_ocsort_pose"),
              "strongsort_pp": ("i964-linking-r9-20260930-v3", "strongsort_pp"), "strongsort_pp_pose": ("i964-hybrids-r10-20260930", "strongsort_pp_pose")}  # fmt: skip
    encoder = "clipreid_vitb16_market1501"
    for path in sorted((args.check / "dev_features/i964-features-r7-20260930" / encoder).rglob("*.npz"))[:: args.every]:
        camera = path.name.split(".")[0]
        clip = path.parent.relative_to(args.check / "dev_features/i964-features-r7-20260930" / encoder)
        with np.load(path) as file:
            data, offsets = {key: file[key] for key in ("rows", "boxes", "scores", "poses", "embeddings", "appearance_valid")}, file["offsets"]
        frames = [DetectionFeatures(index, *(value[first:last] for value in data.values())) for index, (first, last) in enumerate(zip(offsets, offsets[1:], strict=False))]
        for method, (folder, variant) in places.items():
            ids, boxes, origins = follow(frames, method, 59.94005994005994, args.output / "old", AFLink(args.aflink))
            with np.load(args.check / "tracker_matrix" / folder / "tracks" / f"{variant}__{encoder}" / clip / f"{camera}.npz") as saved:
                same = [np.array_equal(ids, saved["track_ids"]), np.array_equal(boxes, saved["boxes"]), np.array_equal(origins, saved["origins"])]
            print(f"{clip}/{camera} {method}: {len(ids)} 本 ID・枠・元の検出の一致 {same}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path(__file__).with_name("validation_set.json"))
    for name in ("matches", "reconstruction", "features"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--aflink", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--check", type=Path, help="#964 の出力の親（outputs/person_tracking/evaluate）")
    parser.add_argument("--every", type=int, default=1, help="--check で使う映像の間隔")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    extract_old(args.output / "old")
    if args.check:
        check(args)
        return
    jobs = [(row, index) for row in json.loads(args.manifest.read_text())["clips"] for index in range(len(row["cameras"]))]
    absent = [job for job in jobs if not (args.features / f"{job[0]['clip'].replace('/', '+')}+{job[0]['cameras'][job[1]]}.npz").exists()]
    jobs = sorted((job for job in jobs if job not in absent), key=lambda job: -job[0]["num_frames"])  # 長いものから始めて、待ち時間を減らす
    print(f"{len(jobs)} videos, {len(absent)} without features", flush=True)
    # ProcessPoolExecutor は max_tasks_per_child を使うと、入れ替えのときに止まることがある（実際に止まった）
    with Pool(args.workers, maxtasksperchild=4) as pool:
        for line in pool.imap(partial(run, args), jobs, chunksize=1):
            print(line, flush=True)


if __name__ == "__main__":
    main()
