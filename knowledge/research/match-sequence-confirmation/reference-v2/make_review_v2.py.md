# make_review_v2.py

````python
"""Build the #3491 terminal-cause review page (v2) for the fixed target points.

Run from the repository root:
  PYTHONPATH=.:knowledge/runs/run-i2753-terminal-cause-gt .venv/bin/python -B \
    make_review_v2.py --targets review_targets.json
Reuses the C1 (#2753) video rendering and row construction without changing them.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path

from build_draft import CAUSES, DETAILS, OUT_DIR, UNDETERMINED
from gt_inputs import CAMERAS, ROOT, read_inputs
from make_review import render_video, review_row

REFERENCE_NAME = "terminal_cause_gt.v1.json"
REFERENCE_SHA256 = "6e95776e4fb5aefbc3faa105898d2a65d32497842e59e87beb099c15d8abca02"
TEMPLATE = Path(__file__).with_name("review_v2.html")
LEAD_S = 2.0
TAIL_S = 2.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--targets", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    data_root = args.data_root.resolve()
    out = data_root / OUT_DIR
    review_root = out / "review_v2"
    (review_root / "videos").mkdir(parents=True, exist_ok=True)

    raw = (out / REFERENCE_NAME).read_bytes()
    if sha256(raw).hexdigest() != REFERENCE_SHA256:
        raise ValueError("terminal-cause reference v1 bytes changed")
    reference = json.loads(raw)
    targets_raw = args.targets.read_bytes()
    targets = json.loads(targets_raw)
    scored = read_inputs(data_root)
    if reference["inputs"] != {
        "v4_manifest_sha256": scored.release.manifest_sha256,
        "projects_sha256": scored.projects_sha256,
    }:
        raise ValueError("Reference refers to different input bytes")
    clips = {clip.v4.clip_id: clip for clip in scored.clips}
    points = {point["clip_id"]: point for point in reference["points"]}
    rows = []
    for target in sorted(targets, key=lambda t: t["clip"]):
        clip_id = f"{reference['video_id']}/{target['clip']}"
        point = points[clip_id]
        if clips[clip_id].v4.split != target["split"]:
            raise ValueError(f"{clip_id}: split differs from the target list")
        row = review_row(clips[clip_id], point)
        # DP-held points need more context than C1's window (0.65 s lead-in,
        # 1.5 s tail): widen both sides to 2.0 s around the same evidence span.
        row["start"] = max(row["start"] - (LEAD_S - 0.65), 0.0)
        row["end"] = row["end"] + (TAIL_S - 1.5)
        row["video"] = row["video"].replace(".mp4", "_w2.mp4")
        row["target"] = {k: target[k] for k in ("reason", "dp_hold", "dp_cause")}
        rows.append(row)
    if len({row["point"]["clip_id"] for row in rows}) != len(targets):
        raise ValueError("duplicate review targets")
    by_camera = {source["camera_id"]: source for source in scored.sources}

    def encode(row: dict) -> str:
        path = review_root / row["video"]
        if path.is_file():
            return f"kept {path.name}"
        clip = clips[row["point"]["clip_id"]]
        start = clip.v4.global_start_sec + row["start"]
        sources = [
            (
                camera,
                data_root / str(by_camera[camera]["path"]),
                start + float(by_camera[camera]["offset_sec"]),
            )
            for camera in CAMERAS
        ]
        render_video(path, sources, row["end"] - row["start"])
        return f"encoded {path.name}"

    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for message in pool.map(encode, rows):
            print(message, flush=True)
    payload = {
        "reference_sha256": REFERENCE_SHA256,
        "targets_sha256": sha256(targets_raw).hexdigest(),
        "causes": CAUSES,
        "details": DETAILS,
        "undetermined": UNDETERMINED,
        "rows": rows,
    }
    inline = json.dumps(payload, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    page = TEMPLATE.read_text(encoding="utf-8").replace("__REVIEW_DATA__", inline)
    index = review_root / "index.html"
    staged = index.with_suffix(".html.new")
    staged.write_text(page, encoding="utf-8")
    staged.replace(index)
    print(f"{len(rows)} review rows: {index}")


if __name__ == "__main__":
    main()

````
