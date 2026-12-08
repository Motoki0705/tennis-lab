"""Prepare learning inputs from the staged match and compare the saved #3927 arrays."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import Counter
from hashlib import sha256
from pathlib import Path
from time import monotonic

import numpy as np

from src.tasks.ball_refiner_3d.post_training.dataset import PreparedDataset
from src.utils.checksum import dual_sha256
from src.utils.io import write_json_atomic
from src.utils.paths import PROJECT_ROOT

PREVIOUS_INPUTS = "61c1f63fe37834e594a62edd472e3aef9e99835aa88631827350c27e1542c43c"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("stage", "baseline-inputs", "smplx", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    receipt = json.loads((args.stage / "receipt.json").read_bytes())
    frozen = PROJECT_ROOT / "knowledge/runs/run-i3927-match-learning-inputs/evidence/post-merge-preparation.json"
    baseline = json.loads(frozen.read_bytes())
    raw = args.baseline_inputs.read_bytes()
    if sha256(raw).hexdigest() != PREVIOUS_INPUTS or baseline["prepared_inputs_sha256"] != PREVIOUS_INPUTS:
        raise ValueError("The prior preparation does not match the #3927 record")
    expected = json.loads(raw)
    if (expected["manifest_sha256"], expected["match_checksums_sha256"]) != (
        receipt["baseline"]["manifest_sha256"], receipt["baseline"]["checksums_sha256"],
    ):
        raise ValueError("The prior preparation refers to a different match inventory")
    expected["manifest_sha256"] = receipt["candidate"]["manifest_sha256"]
    expected["match_checksums_sha256"] = receipt["candidate"]["checksums_sha256"]
    for clip_id, entry in expected["clips"].items():
        name = clip_id.rsplit("/", 1)[1]
        changes = {
            "annotation_sha256": f"ai_annotation/ball_events/{name}.json",
            "scene_index_sha256": f"clips/{name}/scene/scene.json",
        }
        for field, path in changes.items():
            old, new = receipt["files"][path]
            if entry[field] != old:
                raise ValueError(f"A prepared input does not match the transition for {clip_id} {field}")
            entry[field] = new

    output = args.output.resolve()
    output.mkdir(mode=0o700)
    prepared = output / "prepared"
    started = monotonic()
    subprocess.run([
        sys.executable, "-m", "src.tasks.ball_refiner_3d.scripts.post_train", "prepare",
        "--match-directory", str((args.stage / "match_001").resolve()),
        "--manifest-sha256", expected["manifest_sha256"], "--checksums-sha256", expected["match_checksums_sha256"],
        "--smplx", str(args.smplx.resolve(strict=True)), "--output", str(prepared),
    ], check=True)
    prepared_sha = dual_sha256(prepared / "inputs.json")
    dataset = PreparedDataset.load(prepared, prepared_sha, expected["manifest_sha256"])
    if dataset.inputs != expected:
        raise ValueError("The prepared manifest differs outside the recorded input pins")

    counts: Counter[str] = Counter()
    for clip_id, row in dataset.inputs["clips"].items():
        before = baseline["clips"][clip_id]
        archive = prepared / "clips" / row["path"]
        if dual_sha256(archive) != row["sha256"] or row["sha256"] != before["archive_sha256"]:
            raise ValueError(f"Prepared archive bytes changed for {clip_id}")
        with np.load(archive, allow_pickle=False) as arrays:
            digests = {name: sha256(arrays[name].tobytes()).hexdigest() for name in arrays.files}
        if digests != before["arrays"]:
            raise ValueError(f"Prepared array bytes changed for {clip_id}")
        counts.update(digests.keys())
    result = {
        "baseline_prepared_inputs_sha256": PREVIOUS_INPUTS,
        "prepared_inputs_sha256": prepared_sha,
        "manifest_sha256": expected["manifest_sha256"],
        "match_checksums_sha256": expected["match_checksums_sha256"],
        "compared_archives": len(dataset.inputs["clips"]), "arrays_compared": counts.total(),
        "array_counts": dict(counts), "seconds": round(monotonic() - started, 3),
    }
    write_json_atomic(output / "evidence.json", result)
    print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
