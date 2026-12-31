"""既存の追跡（StrongSORT++＋Pose、DINO の検出 0.30、コート選別後）の途切れと ID 変化を、検出の見逃しと突き合わせる。

追跡に使った検出列そのもの（DINO 0.30）の見逃しを数える。新しく比べる YOLOv8・RF-DETR の結果は混ぜない。
"""

from __future__ import annotations

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from labels import player_labels

TRACKS = "outputs/player_association/evaluate/recalibration/i964-r14-20261001/dev/raw-units.jsonl.gz"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mirror", type=Path, required=True)
    parser.add_argument("--hits", type=Path, required=True, help="score_people.py の player_hits_dino-saved.npz")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    players, _ = player_labels(args.mirror)
    hits = np.load(args.hits)["hits"]
    found = {(p.key, p.person[-1], p.frame): (bool(hit), p) for p, hit in zip(players, hits, strict=True)}
    tracks: dict[tuple[str, str, str], list[tuple[int, int | None]]] = defaultdict(list)
    with gzip.open(args.mirror / TRACKS, "rt") as file:
        for row in map(json.loads, file):
            if row["role"] == "player":
                key = f"{row['clip'].replace('/', '+')}+{row['camera']}"
                tracks[key, row["person"], row["near_far"]].append((row["frame"], row["track_id"]))
    cases = []
    for (key, person, side), rows in sorted(tracks.items()):
        previous: tuple[int, int] | None = None
        for frame, track in sorted(rows):
            if track is None:
                continue
            if previous is not None and (frame > previous[0] + 1 or track != previous[1]):
                between = [found[key, person, f] for f in range(previous[0] + 1, frame) if (key, person, f) in found]
                cases.append({"video": key, "person": person, "side": side, "last_frame": previous[0], "next_frame": frame,
                              "gap_frames": frame - previous[0] - 1, "id_before": previous[1], "id_after": track,
                              "id_changed": track != previous[1], "labelled_frames": len(between),
                              "detector_missed": sum(not hit for hit, _ in between),
                              "max_overlap": max((p.overlap for _, p in between), default=0.0)})  # fmt: skip
            previous = (frame, track)
    changed = [case for case in cases if case["id_changed"]]
    result = {"tracker": "StrongSORT++＋Pose", "detector": "DINO 0.30", "id_changes": len(changed), "gaps": len(cases),
              "gaps_with_detector_miss": sum(case["detector_missed"] > 0 for case in cases),
              "gaps_mostly_missed": sum(case["detector_missed"] > case["labelled_frames"] / 2 for case in cases),
              "cases": cases}  # fmt: skip
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=1))
    print({name: value for name, value in result.items() if name != "cases"})
    for case in changed:
        print(case)


if __name__ == "__main__":
    main()
