"""Freeze subsets whose focused half comes from newly rendered views (E004).

The uniform half is the one that ``allocate.py`` draws with the same seed, so a ``far``
subset differs from ``near`` and ``weak`` only in its other half. The publication of the
new views is hard-linked into the pool directory, which must hold every source of a subset.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
from allocate import draw

from src.synthetic_data_generation.dataset.court.scale.publication import contained
from src.utils.data.image_record_store import file_sha256
from src.utils.io import write_json_atomic

PUBLISHED = ("assets", "curves", "memberships", "plans", "requests", "stores")


def link_publication(new_views: Path, pool: Path) -> str:
    """Add the published files to the pool without copying; return the version file name."""
    (version,) = new_views.glob("*.dataset.json")
    files = [version]
    for name in PUBLISHED:
        files += [path for path in (new_views / name).rglob("*") if path.is_file()]
    for source in sorted(files):
        target = pool / source.relative_to(new_views)
        if target.exists():
            if file_sha256(target) != file_sha256(source):
                raise ValueError(f"The pool holds another file at {target}.")
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        os.link(source, target)
    return version.name


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--new-views", type=Path, required=True)
    parser.add_argument("--images", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    pool = args.campaign / "inputs/pool"
    new_version = link_publication(args.new_views, pool)
    version = json.loads((pool / new_version).read_text())
    fresh = []
    for scene in version["scenes"]:
        members = json.loads(contained(pool, scene["accepted_ids_path"]).read_text())
        fresh += [
            {"sample_id": name, "scene_id": scene["scene_id"]}
            for name in members["sample_ids"]
        ]
    half = args.images // 2
    if len(fresh) < args.images - half:
        raise ValueError(
            f"Only {len(fresh)} new views for {args.images - half} places."
        )
    source = {
        "source_manifest": new_version,
        "source_manifest_sha256": file_sha256(pool / new_version),
    }
    views = json.loads((args.campaign / "synthetic-views.json").read_text())
    train = [view for view in views if view["split"] == "train"]
    rng = np.random.default_rng(args.seed)
    chosen = [
        {"sample_id": train[i]["id"], "scene_id": train[i]["scene"]}
        for i in draw(train, np.ones(len(train)), half, rng)
    ]
    weak = json.loads(
        (
            args.campaign / f"inputs/pool/weak-{args.images}-s{args.seed}.subset.json"
        ).read_text()
    )
    shared = {row["sample_id"] for row in weak["samples"]}
    if any(row["sample_id"] not in shared for row in chosen):
        raise ValueError("The uniform half differs from the one that allocate.py drew.")
    chosen += [
        fresh[i] for i in draw(fresh, np.ones(len(fresh)), args.images - half, rng)
    ]
    rng.shuffle(chosen)
    for name, split in (("far", "train"), ("val-far", "val")):
        original = weak if split == "train" else json.loads(
            (args.campaign / f"inputs/pool/val-s{args.seed}.subset.json").read_text()
        )  # fmt: skip
        stem = (
            f"{name}-{args.images}-s{args.seed}"
            if split == "train"
            else f"{name}-s{args.seed}"
        )
        path = pool / f"{stem}.subset.json"
        if path.exists():
            raise FileExistsError(path)
        write_json_atomic(path, {
            **original, "schema": "court_dataset_subset_v2", "additional_sources": [source],
            "samples": chosen if split == "train" else original["samples"],
        })  # fmt: skip
        print(path.name, split)
    scenes = [row["scene_id"] for row in chosen]
    print(
        {s: scenes.count(s) for s in sorted(set(scenes))},
        len(chosen),
        "new",
        len(fresh),
    )


if __name__ == "__main__":
    main()
