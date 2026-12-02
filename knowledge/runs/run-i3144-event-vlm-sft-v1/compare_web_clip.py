"""Compare a replayed Web clip and its MP4 bytes to the full window release."""

from __future__ import annotations

import argparse
import json
from hashlib import file_digest
from itertools import pairwise
from pathlib import Path
from typing import Any


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def rows(root: Path, ref: dict[str, str], clip_id: str) -> list[dict[str, Any]]:
    path = root / ref["path"]
    if sha256(path) != ref["sha256"]:
        raise ValueError(f"Index SHA-256 differs: {path}")
    with path.open(encoding="utf-8") as handle:
        return [
            row for line in handle if (row := json.loads(line))["clip_id"] == clip_id
        ]


def compare(reference: Path, replay: Path, reference_sha256: str) -> dict[str, object]:
    manifest = reference / "manifest.json"
    full = json.loads(manifest.read_text(encoding="utf-8"))
    rebuilt = json.loads((replay / "manifest.json").read_text(encoding="utf-8"))
    if sha256(manifest) != reference_sha256 or (full["scope"], rebuilt["scope"]) != (
        "full",
        "clip",
    ):
        raise ValueError("Expected the pinned full version and a clip replay")
    selected = [
        (split, clip_id, metadata)
        for split, partition in rebuilt["partitions"].items()
        for clip_id, metadata in partition["clips"].items()
    ]
    [(split, clip_id, metadata)] = selected
    original, replayed = full["partitions"][split], rebuilt["partitions"][split]
    if metadata != original["clips"][clip_id]:
        raise ValueError("Clip provenance differs in the replay")
    indexes = {}
    for key in ("candidates", "windows"):
        source = rows(reference, original[key], clip_id)
        target = rows(replay, replayed[key], clip_id)
        if not source or source != target:
            raise ValueError(f"Clip {key} differ in the replay")
        indexes[key] = target
    assets = {
        view["video"]["path"]: view["video"]["sha256"]
        for window in indexes["windows"]
        for view in window["camera_views"]
    }
    for name, digest in assets.items():
        if any(sha256(root / split / name) != digest for root in (reference, replay)):
            raise ValueError(f"Window MP4 differs in the replay: {name}")
    irregular = sum(
        len(
            {
                b - a
                for a, b in pairwise(
                    row["camera_views"][0]["window_clock"]["frame_pts"]
                )
            }
        )
        > 1
        for row in indexes["windows"]
    )
    return {
        "split": split,
        "candidates_matched": len(indexes["candidates"]),
        "windows_matched": len(indexes["windows"]),
        "windows_with_irregular_pts": irregular,
        "media_files_matched": len(assets),
        "full_windows_manifest_sha256": reference_sha256,
        "replayed_clip_manifest_sha256": sha256(replay / "manifest.json"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--reference-sha256", required=True)
    parser.add_argument("--replay", required=True, type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            compare(args.reference, args.replay, args.reference_sha256), sort_keys=True
        )
    )


if __name__ == "__main__":
    main()
