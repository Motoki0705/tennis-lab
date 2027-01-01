"""検証クリップの組を、性質の分布が候補全体に最も近くなるように選ぶ。検出器の結果は使わない。

候補は、3D の身体がある match_001–008 のクリップ（#4891 がテスト用に閉じている match_001 の 11 本を除く）。
設置ごとに 8 本の組を 20,000 通り作り、球径・手前と奥・球の速さ・選手の高さ（手前、奥）・選手の重なりの 6 つの分布が、
候補全体の分布に平均して最も近い組を採る。どのクリップにも 4 秒以上のプレーがあることを条件にする。
選んだ組が validation_set.json と同じことも確かめる。
"""

from __future__ import annotations

import argparse
import json
import warnings
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

BINS = {"ball_px": np.r_[0, 2, 3, 4, 5, 7, 10, 15, 99], "speed": np.r_[-1, 3, 6, 12, 20, 35, 9999], "far_h": np.r_[0, 30, 40, 50, 60, 80, 110, 2000],
        "near_h": np.r_[0, 100, 150, 200, 280, 400, 5000], "overlap": np.r_[-0.1, 0.001, 0.1, 0.3, 1.1], "side": np.r_[-0.5, 0.5, 1.5]}  # fmt: skip
RECORDS = {"match_001": "match_001-v1", "match_002": "match_002-v1", "match_003": "match_003-v1", "match_004": "match_006b-v1",
           "match_005": "match_006b-v1", "match_006": "match_006b-v1", "match_007": "match_007-v2", "match_008": "match_008-v1"}  # fmt: skip
FIRST = {"match_004": "video_000", "match_005": "video_001", "match_006": "video_002"}
SETUPS = {"S1": [["match_001"]], "S2": [["match_002"], ["match_003"]], "S3": [["match_004"], ["match_005"], ["match_006"], ["match_007"]], "S4": [["match_008"]]}
TRIALS, SEED, SIZES, LEAST_SECONDS, FPS = 20_000, 5086, (2, 4, 6, 8), 4, 59.94


def annotation(matches: Path, imported: Path, match: str, clip: str) -> dict[str, list[dict]]:
    path = matches / match / "ai_annotation/ball_positions" / f"{clip}.json"
    record = json.loads((path if path.exists() else imported / match / f"{clip}.json").read_text())
    cameras = record["cameras"] if "cameras" in record else record["annotation"]["ball"]
    return {name: found["frames"] if isinstance(found, dict) else found for name, found in sorted(cameras.items())}


def body(reconstruction: Path, match: str, clip: str) -> Path | None:
    places = [reconstruction / RECORDS[match] / "placed" / f"{match}-{clip}.npz"] if match not in ("match_004", "match_005") else []
    if match in FIRST:
        places.append(reconstruction / "teacher-v5/placed" / f"{FIRST[match]}-{clip}.npz")
    return next((path for path in places if path.exists()), None)


def features(args: argparse.Namespace, item: tuple[str, str]) -> tuple[dict[str, np.ndarray], float] | None:
    """性質ごとの度数と、プレーの秒数。候補にならなければ None。"""
    match, clip = item
    placed = body(args.reconstruction, match, clip)
    frames = annotation(args.matches, args.imported, match, clip)
    seen = {name: np.array([row["state"] == "observed" for row in rows]) for name, rows in frames.items()}
    play = np.flatnonzero(np.array(list(seen.values())).any(0))
    if placed is None or not len(play):
        return None
    views = [tuple(np.array(camera[key]) for key in "KRt") for camera in json.loads((args.reconstruction / RECORDS[match] / "cameras.json").read_text())["cameras"]]
    count = {name: np.zeros(len(edges) - 1) for name, edges in BINS.items()}
    with np.load(placed) as file:
        joints, known = file["joints"], file["joint_valid"]
    balls = [args.reconstruction / RECORDS[match] / "ball" / f"{match}-{clip}.npz"]
    balls += sorted((args.reconstruction / "meiji3-ball3d-v1").rglob(f"{FIRST.get(match, '-')}-{clip}.npz"))
    path = next((path for path in balls if path.exists()), None)
    ball = None
    if path is not None:
        with np.load(path) as file:
            ball = (file["ball_3d"], file["valid"])
    for index, (name, rows) in enumerate(frames.items()):
        K, R, t = views[index]
        center, ok = -R.T @ t, seen[name]
        xy = np.array([row["xy"] or [np.nan] * 2 for row in rows], float)
        if ball is not None:
            place, valid = (value[min(index, len(value) - 1)] for value in ball)
            at = np.clip(np.round(np.arange(len(ok)) * len(place) / len(ok)).astype(int), 0, len(place) - 1)
            use = ok & valid[at] & np.isfinite(place[at]).all(1)
            if use.any():
                points = place[at][use]
                depth = (points @ R.T + t)[:, 2]
                count["ball_px"] += np.histogram(K[0, 0] * 0.067 / np.clip(depth, 0.5, None), BINS["ball_px"])[0]
                count["side"] += np.histogram((np.sign(points[:, 1]) == np.sign(center[1])).astype(float), BINS["side"])[0]
        speed = np.linalg.norm(np.diff(xy, axis=0), axis=1)[ok[1:] & ok[:-1]]
        count["speed"] += np.histogram(speed[np.isfinite(speed)], BINS["speed"])[0]
        local = joints @ R.T + t
        uv = local[..., :2] / np.clip(local[..., 2:], 0.3, None) * K[0, 0] + K[:2, 2]
        uv = np.where((known & (local[..., 2] > 0.3))[..., None], uv, np.nan)
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            low, high = np.nanmin(uv, 2), np.nanmax(uv, 2)
            near = np.sign(np.nanmean(joints[..., 1], 2)) == np.sign(center[1])
        good, height, middle = np.isfinite(low).all(-1) & (known.sum(-1) >= 12), (high - low)[..., 1] * 1.12, (low + high) / 2
        inside = good & (middle[..., 0] > 0) & (middle[..., 0] < 1920) & (middle[..., 1] > 0) & (middle[..., 1] < 1080)
        count["near_h"] += np.histogram(height[inside & near], BINS["near_h"])[0]
        count["far_h"] += np.histogram(height[inside & ~near], BINS["far_h"])[0]
        cover = np.zeros(height.shape)
        for a in range(len(joints)):
            for b in range(len(joints)):
                if a != b:
                    shared = np.clip(np.minimum(high[a], high[b]) - np.maximum(low[a], low[b]), 0, None).prod(-1)
                    cover[a] = np.fmax(cover[a], shared / np.clip((high[a] - low[a]).prod(-1), 1, None))
        count["overlap"] += np.histogram(cover[inside], BINS["overlap"])[0]
    return count, float((play[-1] + 1 - play[0]) / FPS)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("matches", "imported", "reconstruction"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    closed = set(json.loads((args.matches / "match_001/evaluation/splits.json").read_text())["splits"]["test"])
    items = [(path.parents[2].name, path.parent.name) for match in RECORDS for path in sorted((args.matches / match / "clips").glob("*/clip.json"))]
    items = [item for item in items if not (item[0] == "match_001" and item[1] in closed)]
    with ProcessPoolExecutor(6) as pool:
        found = list(pool.map(partial(features, args), items, chunksize=4))
    rows = [(item, *value) for item, value in zip(items, found, strict=True) if value is not None]
    seconds, random = np.array([row[2] for row in rows]), np.random.default_rng(SEED)
    chosen = []
    for setup, parts in SETUPS.items():
        members = [np.array([index for index, row in enumerate(rows) if row[0][0] in part]) for part in parts]
        everyone = np.concatenate(members)
        for size in SIZES:  # 2・4・6 本の組は案として比べた。乱数の並びをそろえるため、ここでも作る
            share = size // len(members)
            if share < 1:
                continue
            picks = np.concatenate([np.stack([random.permutation(group)[:share] for _ in range(TRIALS)]) for group in members], 1)
            apart = []
            for name in BINS:
                table = np.stack([row[1][name] for row in rows])
                population, picked = table[everyone].sum(0), table[picks].sum(1)
                apart.append(0.5 * np.abs(picked / np.clip(picked.sum(1, keepdims=True), 1, None) - population / population.sum()).sum(1))
            distance, long_enough = np.stack(apart, 1).mean(1), (seconds[picks] >= LEAST_SECONDS).all(1)
            best = np.flatnonzero(long_enough)[np.argmin(distance[long_enough])]
        print(f"{setup}: 候補 {len(everyone)} 本、分布のずれ {distance[best]:.3f}（無作為な組の中央値 {np.median(distance):.3f}）")
        chosen += ["/".join(rows[index][0]) for index in picks[best]]
    saved = [row["clip"] for row in json.loads(Path(__file__).with_name("validation_set.json").read_text())["clips"]]
    print("validation_set.json と同じ:", sorted(chosen) == sorted(saved))


if __name__ == "__main__":
    main()
