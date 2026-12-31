"""目視の判断から、球の中心の補完ファイルを作る。番号は ball_gaps.py の確認シートの番号。

CANDIDATE: 背景との差の頂点を、球と確かめて採用した番号。
READ: 球は見えるが頂点が別のもの（体・ラケット）に付いた、または切り出しの外にあった番号。
      値は予想位置（整数に丸めた center）から読み取った球の中心までの画素。
どちらにもない番号は、見えない・隠れている・判断できないとして採点しない。
CANDIDATE のうち、前後の点から予想した位置と PATH_LIMIT 画素を超えて離れるものは背景のちらつきを疑い、採用しない。
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from geometry import CLIPS, ball_rows

CANDIDATE = """
4-6 10-23 33-35 42 44-46 55 58 66 68-71 74-75 84-90 92 96-99 102 104-110 112 114-116 139-140 161 164-165 170
184-185 188-190 212-214 217-223 243 253 255-258 267-276 279-280 287-289 291-292 301 303 307 311-312 323 325-331
333-335 344-345 347 353 361 363 372 374-375 378-381 406-410 413-421 423-426 431-432 440 442-454 462-463 472-475 482
484-485 487-489 500 504-511 513 521-522 533-534 536 538-554 562 564-565 567-568 570 612-617 639-650 652 660-673
681-682 687 689 691-696 709-716 719-732 737 742-746 759 763-764 768-771 781-788 798 800 807-814 816-820 822-823
847-851 858-859 869-871
"""


PATH_LIMIT = 4.0


def tile(x: float, y: float) -> tuple[float, float]:
    """確認シート（48 画素を 3 倍）のタイル上の座標から。"""
    return x / 3 - 24.5, y / 3 - 24.5


READ: dict[int, tuple[float, float]] = {
    **{number: tile(*xy) for number, xy in {
        159: (70, 72), 160: (72, 74), 162: (72, 74), 163: (72, 76), 191: (77, 68), 224: (70, 71), 225: (71, 77),
        226: (70, 77), 304: (70, 79), 305: (76, 72), 362: (121, 22), 364: (107, 27), 365: (101, 20), 366: (96, 18),
        404: (71, 77), 461: (7, 72), 464: (84, 112), 465: (88, 130), 471: (31, 58), 588: (69, 90), 589: (52, 132),
        608: (74, 77), 618: (70, 74), 619: (73, 76), 698: (74, 86), 699: (72, 86), 733: (38, 71), 738: (74, 81),
        739: (72, 78), 740: (73, 77), 741: (72, 79), 760: (71, 75), 761: (72, 77), 762: (68, 80), 765: (75, 73),
        815: (68, 86),
    }.items()},
    # 160 画素を 2.4 倍にした広い切り出しから
    264: (3.7, 31.6), 265: (4.5, 23.3), 266: (3.7, 14.9), 352: (17.0, 2.8), 354: (27.8, -0.1), 356: (17.4, -4.7),
    357: (9.5, -5.5), 358: (12.4, -5.5), 359: (17.8, -8.4), 360: (12.0, -8.8), 560: (4.1, 39.1), 561: (3.3, 25.8),
    571: (-19.3, -4.3), 572: (-36.8, -7.6), 573: (-55.1, -10.1), 574: (-72.6, -13.0), 590: (-12.6, 34.1),
    591: (-17.6, 48.7), 592: (-23.0, 63.7), 593: (-27.6, 78.3), 598: (-3.0, 74.9), 599: (0.3, 62.4), 600: (1.6, 48.7),
    601: (1.6, 36.2), 602: (1.2, 23.7), 603: (0.3, 11.2), 653: (27.8, -14.3), 654: (28.7, 0.8), 655: (20.3, 0.8),
    656: (22.0, 0.8), 657: (25.3, -0.5), 659: (2.8, 3.7), 747: (-35.1, -20.9), 748: (-42.6, -33.8), 749: (-54.3, -51.8),
    750: (-59.7, -67.2), 751: (-72.2, -79.0), 752: (-10.9, -21.8), 753: (-57.6, -41.8), 754: (-30.9, -21.8),
    755: (-20.5, -9.3), 756: (-13.0, -5.9), 757: (-10.1, -3.0), 758: (-5.9, 1.2), 789: (15.8, 4.1),
}  # fmt: skip


def candidates() -> set[int]:
    result: set[int] = set()
    for part in CANDIDATE.split():
        first, _, last = part.partition("-")
        result.update(range(int(first), int(last or first) + 1))
    return result


def path_error(frame: int, known: dict[int, np.ndarray], reach: int = 6) -> float | None:
    """前後の点だけから 2 次式で予想した位置との差。前後どちらかが足りなければ None。"""
    near = sorted((abs(other - frame), other) for other in known if other != frame and abs(other - frame) <= reach)
    frames = [other for _, other in near[:6]]
    if sum(other < frame for other in frames) < 2 or sum(other > frame for other in frames) < 2:
        return None
    offsets = np.array(frames) - frame
    fit = np.polyfit(offsets, np.stack([known[other] for other in frames]), min(2, len(frames) - 2))
    return float(np.hypot(*(fit[-1] - known[frame])))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mirror", type=Path, required=True)
    parser.add_argument("--gaps", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    accepted = candidates()
    if accepted & READ.keys():
        raise ValueError(f"Decided twice: {sorted(accepted & READ.keys())}")
    gaps = json.loads(args.gaps.read_text())
    known: dict[tuple[str, int], dict[int, np.ndarray]] = defaultdict(dict)
    for clip in CLIPS:
        for camera in range(3):
            for row in ball_rows(args.mirror, clip, camera):
                if row["point"]["kind"] == "observed":
                    known[clip, camera][row["frame_index"]] = np.array(row["point"]["xy_native"])
    positions = {}
    for gap in gaps:
        number = gap.get("id")
        if number in accepted:
            positions[number] = np.array(gap["candidate"])
        elif number in READ:
            positions[number] = np.round(gap["center"]) + READ[number]
        if number in positions:
            known[gap["clip"], gap["camera"]][gap["frame"]] = positions[number]
    doubtful = []
    for gap in gaps:
        if gap.get("id") in accepted:
            error = path_error(gap["frame"], known[gap["clip"], gap["camera"]])
            if error is not None and error > PATH_LIMIT:
                doubtful.append((gap, round(error, 1)))
    for gap, _ in doubtful:
        del positions[gap["id"]], known[gap["clip"], gap["camera"]][gap["frame"]]
    print("軌道から外れて採用しなかった番号:", [(gap["id"], error) for gap, error in doubtful])
    rows = []
    for gap in gaps:
        number = gap.get("id")
        xy = positions.get(number)
        if xy is not None:
            decision = "visible"
        elif not gap["inside"]:
            decision = "out_of_frame"
        else:
            decision = "not_visible" if number is not None else "between_points"
        rows.append({"clip": gap["clip"], "camera": f"cam{gap['camera']}", "frame": gap["frame"], "source_kind": gap["kind"],
                     "id": number, "decision": decision, "xy": None if xy is None else [round(float(v), 1) for v in xy]})  # fmt: skip
    args.output.write_text("[\n" + ",\n".join(json.dumps(row) for row in rows) + "\n]\n")
    print(Counter((row["source_kind"], row["decision"]) for row in rows))
    errors = []
    for row in rows:
        if row["decision"] == "visible":
            error = path_error(row["frame"], known[row["clip"], int(row["camera"][3])])
            errors.append((error if error is not None else -1.0, row["id"], row["clip"][6:], row["camera"], row["frame"]))
    checked = [error for error, *_ in errors if error >= 0]
    print("軌道との差 px: 確認できた数", len(checked), "中央", np.median(checked).round(2), "95%", np.percentile(checked, 95).round(1))
    print("4px 超:", [(number, clip, camera, frame, round(error, 1)) for error, number, clip, camera, frame in errors if error > 4])
    reference = [error for (clip, camera), points in known.items() for frame in points
                 if (error := path_error(frame, points)) is not None]  # fmt: skip
    print("既存の注釈を含む全点での差: 中央", np.median(reference).round(2), "95%", np.percentile(reference, 95).round(1))


if __name__ == "__main__":
    main()
