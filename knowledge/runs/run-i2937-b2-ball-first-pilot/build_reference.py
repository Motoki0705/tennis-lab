"""Freeze the oracle clip spans and reference serve/terminal frames.

The spans and splits come from the multiview-v5 release. The reference opening
serve and terminal frames are the rows the stage A evaluator (``point_outcome
evaluate-stored``) derived from the V4 annotation and the terminal-cause GT.
Only the coverage score reads this file; window construction does not.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

from src.utils.io import load_json, write_json_atomic

V5_MANIFEST_SHA256 = "50851e22"  # prefix of the stage A release pin


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest_path = args.release / "manifest.json"
    manifest_sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    if not manifest_sha.startswith(V5_MANIFEST_SHA256):
        raise ValueError("Release manifest differs from the stage A pin")
    evaluation = load_json(args.evaluation)
    if evaluation["boundaries"] != "oracle_clip":
        raise ValueError("Use the oracle-boundary evaluation")
    splits = {
        clip: split
        for split in ("train", "val", "test")
        for clip in load_json(manifest_path)["splits"][split]["clip_ids"]
    }
    rows = []
    for row in evaluation["rows"]:
        clip_id = row["clip_id"]
        name = clip_id.split("/")[1]
        clip = load_json(
            args.release / "videos" / "video_000" / "clips" / name / "clip.json"
        )
        rows.append(
            {
                "clip_id": clip_id,
                "split": splits[clip_id],
                "fps": clip["fps"],
                "num_frames": clip["num_frames"],
                "global_start_sec": clip["global_start_sec"],
                "global_end_sec": clip["global_end_sec"],
                "reference_opening_frame": row["reference_opening_frame"],
                "reference_terminal_frame": row["reference_terminal_frame"],
            }
        )
    rows.sort(key=lambda r: r["global_start_sec"])
    write_json_atomic(
        args.output,
        {
            "release_manifest_sha256": manifest_sha,
            "evaluation_sha256": hashlib.sha256(
                args.evaluation.read_bytes()
            ).hexdigest(),
            "terminal_gt_sha256": evaluation["terminal_gt_sha256"],
            "clips": rows,
        },
    )


if __name__ == "__main__":
    main()
