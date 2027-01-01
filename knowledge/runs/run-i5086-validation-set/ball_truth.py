"""検証セットの球の注釈を 1 つの形にそろえ、3D の球から予想位置・手前と奥・球径を求める。"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from player_truth import BODIES, FIRST, sources

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "run-i5086-2d-limits"))
from labels import BallVideo  # noqa: E402

BALL_DIAMETER_M = 0.0670
SIDE_GAP = 10  # 3D がないコマは、前後このコマ数以内の 3D から側と球径を決める
# 見えるとされた状態。ほかの状態（推定・補間・不明）は、目視で見直したものだけを採点に使う
VISIBLE = {"observed"}
OUTSIDE = {"out_of_frame"}
IDLE = {"no_active_ball"}


@dataclass(frozen=True)
class BallLabels:
    """1 映像の注釈。expected は 3D の球の投影（前後のずれを足した予想位置）、side は near / far / unknown。"""

    state: np.ndarray
    xy: np.ndarray
    expected: np.ndarray
    side: np.ndarray
    diameter_px: np.ndarray


def annotation(matches: Path, imported: Path, row: dict) -> dict[str, list[dict]]:
    match, clip = row["clip"].split("/")
    if row["ball"]["source"] == "match":
        cameras = json.loads((matches / match / "ai_annotation/ball_positions" / f"{clip}.json").read_text())["cameras"]
        return {camera: found["frames"] for camera, found in cameras.items()}
    return dict(json.loads((imported / match / f"{clip}.json").read_text())["annotation"]["ball"])


def nearest_filled(values: np.ndarray, limit: int) -> np.ndarray:
    """[T, ...] の欠けを、前後 limit コマ以内の値から線形に埋める。"""
    frames = np.arange(len(values))
    flat = values.reshape(len(values), -1)
    known = np.flatnonzero(np.isfinite(flat).all(1))
    if not len(known):
        return values
    filled = np.stack([np.interp(frames, known, column[known]) for column in flat.T], 1)
    filled[np.abs(frames[:, None] - known[None]).min(1) > limit] = np.nan
    return filled.reshape(values.shape)


def labels(matches: Path, imported: Path, reconstruction: Path, row: dict) -> dict[str, BallLabels]:
    clip, count = row["clip"], row["num_frames"]
    match, name = clip.split("/")
    _, _, views = sources(matches, reconstruction, clip, count)
    path = reconstruction / BODIES.get(match, "-") / "ball" / f"{match}-{name}.npz"
    if not path.exists():
        path = reconstruction / "meiji3-ball3d-v1" / f"{FIRST[match]}-{name}.npz"
    with np.load(path) as file:
        world = np.where(file["valid"][..., None], file["ball_3d"], np.nan).astype(float)
    found = annotation(matches, imported, row)
    result = {}
    for index, camera in enumerate(row["cameras"]):
        rows = found[camera]
        if [item["frame"] for item in rows] != list(range(count)):
            raise ValueError(f"{clip}/{camera}: expected one label per frame")
        state = np.array([item["state"] for item in rows], dtype=object)
        xy = np.array([item["xy"] if item["xy"] is not None else (np.nan, np.nan) for item in rows], float)
        filled = nearest_filled(world[index], SIDE_GAP)
        usable = np.isfinite(filled[:, 0])
        depth = np.full(count, np.nan)
        depth[usable] = (filled[usable] @ views[index].camera.rotation.T + views[index].camera.translation)[:, 2]
        usable &= np.nan_to_num(depth, nan=-1) > 0.3
        projected = np.full((count, 2), np.nan)
        projected[usable] = views[index].filmed(filled[usable][:, None], np.flatnonzero(usable))[:, 0]
        seen = np.isin(state, list(VISIBLE))
        offset = np.where(seen[:, None], xy - projected, np.nan)
        known = np.flatnonzero(np.isfinite(offset[:, 0]))
        expected = np.full((count, 2), np.nan)
        for frame in np.flatnonzero(usable):
            near = known[np.argsort(np.abs(known - frame))[:7]]
            expected[frame] = projected[frame] + (np.median(offset[near], 0) if len(near) else 0)
        same = np.sign(filled[:, 1]) == np.sign(views[index].camera.center[1])
        side = np.where(np.isfinite(filled[:, 1]), np.where(same, "near", "far"), "unknown").astype(object)
        diameter = np.where(usable, views[index].camera.intrinsic[0, 0] * BALL_DIAMETER_M / depth, np.nan)
        result[camera] = BallLabels(state, xy, expected, side, diameter)
    return result


def final_truth(matches: Path, imported: Path, reconstruction: Path, row: dict, supplement: dict[tuple[str, str], list[dict]]) -> dict[str, BallVideo]:
    """採点に使う正解。見えている球は、注釈の observed と、目視で補った点。

    画面の外は、注釈の out_of_frame と、ポイント中で 3D の球の投影が画面の外にあるコマ。それ以外は採点しない。
    """
    result = {}
    for camera, found in labels(matches, imported, reconstruction, row).items():
        state = np.full(len(found.state), "excluded", dtype=object)
        xy = np.full_like(found.xy, np.nan)
        seen = np.isin(found.state, list(VISIBLE))
        state[seen], xy[seen] = "visible", found.xy[seen]
        for item in supplement.get((row["clip"], camera), []):
            if seen[item["frame"]]:
                raise ValueError(f"{row['clip']}/{camera} frame {item['frame']}: the supplement would replace a label")
            if item["decision"] == "visible":
                state[item["frame"]], xy[item["frame"]] = "visible", item["xy"]
        known = np.isfinite(found.expected[:, 0])
        inside = (found.expected >= 0).all(1) & (found.expected < (1920, 1080)).all(1)
        away = np.isin(found.state, list(OUTSIDE)) | (known & ~inside & ~np.isin(found.state, list(IDLE)))
        state[away & (state == "excluded")] = "out_of_frame"
        result[camera] = BallVideo(state, xy, found.side, found.diameter_px, seen)
    return result


def read_supplement(path: Path) -> dict[tuple[str, str], list[dict]]:
    result: dict[tuple[str, str], list[dict]] = {}
    for item in json.loads(path.read_text()):
        result.setdefault((item["clip"], item["camera"]), []).append(item)
    return result
