"""球の注釈が欠けたコマを目視で見直すためのシートを作り（sheets）、判断を補完ファイルにまとめる（collect）。

見直すのは、ポイント中で、球の位置を予想できる（3D の球の投影がある、または前後 8 コマ以内に注釈がある）コマ。
`no_active_ball` と `out_of_frame` は見直さない。映像を見て「隠れている」とされた `estimated`（match_002・003・008 など）は
一部だけを抜き取って確かめる。検出器の出力は使わない。
見直す人の正確さを測るため、答えの分かるコマを混ぜる:
  shown  注釈で見えているコマを、そのまま出す（「見える」と答えるべき）
  empty  注釈の球から 30〜45 画素ずらした場所を出す（「見えない」と答えるべき）
どれが混ぜたコマかは key.json だけに書き、シートからは分からない。
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from ball_truth import labels

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "run-i5086-2d-limits"))
from ball_supplement import path_error  # noqa: E402

TILE, COLUMNS, ROWS = 144, 5, 8
BACKGROUND = (-16, -12, -8, -5, 5, 8, 12, 16)
REACH = 8  # 3D がないとき、注釈のあるコマからこのコマ数以内なら 2D の線形補間で予想する
HIDDEN = {"estimated", "occlusion_estimated"}  # 映像を見た人が「隠れている」とした状態（match_001 の estimated は除く）
HIDDEN_SHARE, CONTROL_SHARE = 0.10, 0.05
AUDIT = 10
PATH_LIMIT = 4.0  # 前後の点から予想した位置とこれ以上離れる判断は採用しない（球径がこれより大きければ球径）


def wanted(task: tuple[Path, Path, Path, dict]) -> list[dict]:
    matches, imported, reconstruction, row = task
    random = np.random.default_rng([5086, sum(map(ord, row["clip"]))])
    items = []
    for camera, found in labels(matches, imported, reconstruction, row).items():
        seen = np.flatnonzero(found.state == "observed")
        frames = np.arange(len(found.state))
        line = np.stack([np.interp(frames, seen, found.xy[seen, axis]) for axis in range(2)], 1)
        distance = np.abs(frames[:, None] - seen[None]).min(1)
        size = np.interp(frames, frames[np.isfinite(found.diameter_px)], found.diameter_px[np.isfinite(found.diameter_px)])

        def item(frame: int, center: np.ndarray, kind: str, where: str = camera, width: np.ndarray = size) -> dict:
            return {"clip": row["clip"], "camera": where, "frame": int(frame), "kind": kind, "center": [float(v) for v in center],
                    "half": int(np.ceil(max(24, 2.5 * width[frame])))}  # fmt: skip

        gaps = []
        for frame in np.flatnonzero(~np.isin(found.state, ["observed", "no_active_ball", "out_of_frame"])):
            state = found.state[frame]
            known = np.isfinite(found.expected[frame, 0])
            center = found.expected[frame] if known else line[frame]
            inside = 0 <= center[0] < 1920 and 0 <= center[1] < 1080
            if not inside or not (known or distance[frame] <= REACH):
                continue
            sampled = state in HIDDEN and not row["clip"].startswith("match_001")
            if not sampled or random.random() < HIDDEN_SHARE:
                gaps.append(item(frame, center, state))
        controls = []
        if gaps:
            close = seen[np.abs(seen[:, None] - np.array([gap["frame"] for gap in gaps])[None]).min(1) <= 30]
            picks = random.permutation(close)[: 2 * int(np.ceil(CONTROL_SHARE * len(gaps)))]
            for index, frame in enumerate(picks):
                angle, far = random.uniform(0, 2 * np.pi), random.uniform(30, 45) + 1.5 * size[frame]
                moved = found.xy[frame] + far * np.array([np.cos(angle), np.sin(angle)])
                if index % 2 == 0:
                    controls.append(item(frame, found.xy[frame] + random.uniform(-2, 2, 2), "shown"))
                elif 0 <= moved[0] < 1920 and 0 <= moved[1] < 1080:
                    controls.append({**item(frame, moved, "empty"), "half": 24})
        items += sorted(gaps + controls, key=lambda value: value["frame"])
    return items


def crops(task: tuple[Path, list[dict]]) -> list[tuple[np.ndarray, np.ndarray]]:
    path, items = task
    cv2.setNumThreads(1)
    need: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for number, item in enumerate(items):
        for slot, shift in enumerate((0, *BACKGROUND)):
            need[item["frame"] + shift].append((number, slot))
    stacks: list[dict[int, np.ndarray]] = [{} for _ in items]
    capture, index, last = cv2.VideoCapture(str(path)), 0, max(need)
    while index <= last and capture.grab():
        if index in need:
            image = capture.retrieve()[1]
            for number, slot in need[index]:
                half = items[number]["half"]
                x, y = (int(round(value)) for value in items[number]["center"])
                rows, columns = np.clip(np.arange(y - half, y + half), 0, 1079), np.clip(np.arange(x - half, x + half), 0, 1919)
                stacks[number][slot] = image[np.ix_(rows, columns)]
        index += 1
    return [(stack[0], np.median([image for slot, image in stack.items() if slot], 0).astype(np.uint8)) for stack in stacks]


def candidate(image: np.ndarray, background: np.ndarray) -> tuple[np.ndarray, tuple[float, float]]:
    """背景との差の地図と、予想位置の近くで差が最大の山の重心（切り出し内の画素）。"""
    half = len(image) // 2
    difference = np.abs(image.astype(np.float32) - background.astype(np.float32)).max(2)
    smooth = cv2.GaussianBlur(difference, (0, 0), half / 24)
    grid = np.mgrid[: smooth.shape[0], : smooth.shape[1]] - half
    near = np.where(np.hypot(*grid) <= half * 0.42, smooth, -1)
    y, x = np.unravel_index(int(near.argmax()), smooth.shape)
    if smooth[y, x] == 0:  # 背景とまったく同じ。候補がないので、予想位置に印を付ける
        return smooth, (float(half), float(half))
    reach = half // 3
    top, left = max(y - reach, 0), max(x - reach, 0)
    patch = smooth[top : y + reach + 1, left : x + reach + 1]
    parts = cv2.connectedComponents((patch > 0.5 * smooth[y, x]).astype(np.uint8))[1]
    inside = parts == parts[y - top, x - left]
    rows, columns = np.nonzero(inside)
    weight = patch[inside]
    return smooth, (float((columns * weight).sum() / weight.sum() + left), float((rows * weight).sum() / weight.sum() + top))


def tile_pair(item: dict, pair: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    smooth, (x, y) = candidate(*pair)
    if item["kind"] == "audit":  # 注釈の位置そのものに印を付ける
        x, y = (item["center"][axis] - int(round(item["center"][axis])) + item["half"] for axis in range(2))
    half, scale = item["half"], TILE / (2 * item["half"])
    corner = [int(round(value)) - half for value in item["center"]]
    item["candidate"] = [corner[0] + x, corner[1] + y]
    low, high = np.percentile(pair[0], (1, 99.5))
    stretched = np.clip((pair[0] - low) / max(high - low, 24) * 255, 0, 255).astype(np.uint8)
    left = cv2.resize(stretched, (TILE, TILE), interpolation=cv2.INTER_CUBIC)
    contrast = np.clip(smooth / max(float(smooth.max()), 12) * 255, 0, 255).astype(np.uint8)
    right = cv2.cvtColor(cv2.resize(contrast, (TILE, TILE), interpolation=cv2.INTER_CUBIC), cv2.COLOR_GRAY2BGR)
    spot = (int((x + 0.5) * scale), int((y + 0.5) * scale))
    cv2.circle(right, spot, 15, (0, 220, 0), 1, cv2.LINE_AA)
    for a, b in ((spot[0], 0), (0, spot[1])):  # 元画像側は縁の目盛りだけで候補の位置を示す
        cv2.rectangle(left, (a - 2, b - 2), (a + 2, b + 7), (0, 255, 255), -1)
    return np.hstack([left, right])


def sampled(task: tuple[Path, Path, Path, dict]) -> list[dict]:
    """注釈で見えている球から、クリップごとに AUDIT 個を無作為に選ぶ（注釈の正しさの抜き取り確認）。"""
    matches, imported, reconstruction, row = task
    random = np.random.default_rng([5087, sum(map(ord, row["clip"]))])
    found = labels(matches, imported, reconstruction, row)
    pool = [(camera, int(frame)) for camera, one in found.items() for frame in np.flatnonzero(one.state == "observed")]
    picks = sorted(pool[index] for index in random.permutation(len(pool))[:AUDIT])
    return [{"clip": row["clip"], "camera": camera, "frame": frame, "kind": "audit", "center": found[camera].xy[frame].tolist(),
             "half": int(np.ceil(max(24, 2.5 * np.nan_to_num(found[camera].diameter_px[frame], nan=8))))} for camera, frame in picks]  # fmt: skip


def sheets(args: argparse.Namespace) -> None:
    args.output.mkdir(parents=True, exist_ok=True)
    clips = json.loads(args.manifest.read_text())["clips"]
    source = sampled if args.action == "audit" else wanted
    with ProcessPoolExecutor(args.workers) as pool:
        items = [item for part in pool.map(source, [(args.matches, args.imported, args.reconstruction, row) for row in clips]) for item in part]
        groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
        for item in items:
            groups[item["clip"], item["camera"]].append(item)
        tasks = [(args.matches / clip.split("/")[0] / "clips" / clip.split("/")[1] / "media" / f"{camera}.mp4", part)
                 for (clip, camera), part in groups.items()]  # fmt: skip
        images = [image for part in pool.map(crops, tasks) for image in part]
    ordered = [item for part in groups.values() for item in part]
    page = COLUMNS * ROWS
    for start in range(0, len(ordered), page):
        sheet = np.full((ROWS * (TILE + 18), COLUMNS * (2 * TILE + 8), 3), 255, np.uint8)
        for offset, (item, pair) in enumerate(zip(ordered[start : start + page], images[start : start + page], strict=True)):
            item["id"] = start + offset
            top, left = offset // COLUMNS * (TILE + 18) + 18, offset % COLUMNS * (2 * TILE + 8)
            sheet[top : top + TILE, left : left + 2 * TILE] = tile_pair(item, pair)
            name = f"#{item['id']} {item['clip'][8:9]}/{item['clip'][-3:]} {item['camera'][-1]} f{item['frame']}"
            cv2.putText(sheet, name, (left + 2, top - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.imwrite(str(args.output / f"sheet_{start // page:03d}.png"), sheet)
    (args.output / "key.json").write_text(json.dumps(ordered))
    print(json.dumps(Counter(item["kind"] for item in ordered), ensure_ascii=False), len(ordered), "sheets", -(-len(ordered) // page))


def numbers(text: str) -> list[int]:
    result: list[int] = []
    for first, last in re.findall(r"(\d+)(?:-(\d+))?", text):
        result += range(int(first), int(last or first) + 1)
    return result


def collect(args: argparse.Namespace) -> None:
    """判断ファイル（{"sheet": {"c": "番号", "n": "番号", "r": {"番号": [x, y]}}}）をまとめ、混ぜたコマで正確さを測る。"""
    items = json.loads((args.output / "key.json").read_text())
    decided: dict[int, tuple[str, list[float] | None]] = {}
    for path in sorted(args.decisions.glob("*.json")):
        for found in json.loads(path.read_text()).values():
            answers = [(number, "c", None) for number in numbers(found["c"])] + [(number, "n", None) for number in numbers(found["n"])]
            answers += [(int(number), "r", xy) for number, xy in found["r"].items()]
            for number, answer, xy in answers:
                if number in decided:
                    raise ValueError(f"{path.name}: #{number} was decided twice")
                decided[number] = (answer, xy)
    if missing := sorted({item["id"] for item in items} - decided.keys()):
        raise ValueError(f"{len(missing)} undecided: {missing[:20]}")
    clips = {row["clip"]: row for row in json.loads(args.manifest.read_text())["clips"]}
    with ProcessPoolExecutor(args.workers) as pool:
        found = dict(zip(clips, pool.map(labels, *zip(*[(args.matches, args.imported, args.reconstruction, row) for row in clips.values()], strict=True)), strict=True))  # fmt: skip
    known = {(clip, camera): {int(frame): one.xy[frame] for frame in np.flatnonzero(one.state == "observed")}
             for clip, cameras in found.items() for camera, one in cameras.items()}  # fmt: skip
    for item in items:
        answer, xy = decided[item["id"]]
        half = item["half"]
        item["xy"] = None
        if answer == "c":
            item["xy"] = item["candidate"]
        elif answer == "r" and xy is not None:
            corner = [int(round(value)) - half for value in item["center"]]
            item["xy"] = [corner[axis] + xy[axis] / (TILE / (2 * half)) - 0.5 for axis in range(2)]
        if item["xy"] is not None and item["kind"] not in ("shown", "empty"):
            known[item["clip"], item["camera"]][item["frame"]] = np.array(item["xy"])
    control: Counter[str] = Counter()
    errors, rows = [], []
    points_kept: dict[str, dict[str, list[list[float]]]] = {}
    for item in items:
        points = known[item["clip"], item["camera"]]
        if item["kind"] in ("shown", "empty"):
            control[f"{item['kind']}: {'見える' if item['xy'] else '見えない'}"] += 1
            if item["kind"] == "shown" and item["xy"]:
                errors.append(float(np.hypot(*(np.array(item["xy"]) - points[item["frame"]]))))
            continue
        decision = "visible" if item["xy"] else "not_visible"
        if item["xy"]:
            error = path_error(item["frame"], points)
            if error is not None and error > max(PATH_LIMIT, item["half"] / 2.5):
                decision, item["xy"] = "off_path", None
        rows.append((item["kind"], decision))
        if item["xy"]:
            points_kept.setdefault(item["clip"], {}).setdefault(item["camera"], []).append([item["frame"], *(round(value, 1) for value in item["xy"])])
    counts = {state: dict(Counter(decision for kind, decision in rows if kind == state)) for state in sorted({kind for kind, _ in rows})}
    record = {"reviewed": counts, "control_tiles": dict(control), "control_error_px_median_p95": np.percentile(errors, [50, 95]).round(2).tolist()}
    lines = [f' "{clip}": {{' + ", ".join(f'"{camera}": {json.dumps(sorted(found))}' for camera, found in sorted(cameras.items())) + "}" for clip, cameras in sorted(points_kept.items())]
    args.supplement.write_text('{"review": ' + json.dumps(record, ensure_ascii=False) + ',\n"points": {\n' + ",\n".join(lines) + "\n}}\n")
    print("混ぜたコマ:", dict(control), "位置の差 px 中央/95%", np.percentile(errors, [50, 95]).round(2))
    for state, count in counts.items():
        print(state, count)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("sheets", "collect", "audit"))
    parser.add_argument("--manifest", type=Path, default=Path(__file__).with_name("validation_set.json"))
    for name in ("matches", "imported", "reconstruction", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--decisions", type=Path, help="collect で読む判断ファイルのフォルダ")
    parser.add_argument("--supplement", type=Path, help="collect で書く補完ファイル")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    collect(args) if args.action == "collect" else sheets(args)


if __name__ == "__main__":
    main()
