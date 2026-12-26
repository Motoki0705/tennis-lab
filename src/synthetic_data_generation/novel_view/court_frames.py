"""Bind the fixed cameras to the reference court without exporting image labels."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from src.synthetic_data_generation.dataset.court.sample_store import open_court_store

from .prepare import check_pair, rigid


def export_frames(root: Path, inputs: Path, output: Path, *, training: bool) -> None:
    fixed = json.loads(Path(__file__).with_name("pairs.json").read_text())
    pairs = (
        json.loads(Path(__file__).with_name("train_pairs.json").read_text())
        if training
        else {name: row[2] for name, row in fixed.items()}
    )
    if training and set(pairs) != {"B00", "B01"}:
        raise ValueError("Unexpected training venues")
    result = {}
    for name, ids in pairs.items():
        store = open_court_store(root / name / "datasets/court")
        if store.descriptor["index_sha256"] != fixed[name][1]:
            raise ValueError("Unpinned dataset")
        for i, (a, b) in enumerate(ids):
            case = f"{name}-train-{i:02d}" if training else f"{name}-{i}"
            ref, other = store.record(a), store.record(b)
            check_pair(ref, other, training=training)
            geometry = ref["target_court"]["binding"]["scene_from_court"]
            rigid(np.array(geometry, dtype=float).reshape(4, 4))
            source = (inputs / case / "scene.json").read_bytes()
            scene = json.loads(source)
            for key, rec in (("contexts", ref), ("targets", other)):
                (camera,) = scene[key]
                if not np.array_equal(
                    np.asarray(camera["c2w"]).ravel(), rec["camera"]["camera_to_scene"]
                ):
                    raise ValueError("Camera record mismatch")
            result[case] = {
                "scene_from_court": geometry,
                "scene_sha256": hashlib.sha256(source).hexdigest(),
            }
    if sorted(result) != sorted(p.name for p in inputs.iterdir()):
        raise ValueError("Mismatched case inventory")
    with output.open("x") as handle:
        json.dump(result, handle, sort_keys=True, allow_nan=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path("data/synthetic_data_generation/scenes")
    )
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train", action="store_true")
    args = parser.parse_args()
    export_frames(args.root, args.inputs, args.output, training=args.train)
