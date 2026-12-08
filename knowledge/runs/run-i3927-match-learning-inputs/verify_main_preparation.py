"""Rebuild the match preparation on main and compare it with the recorded arrays."""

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

from src.tasks.ball_refiner_3d.post_training.dataset import (
    PreparedDataset,
    sha256_file,
    verify_file,
)
from src.utils.io import write_json_atomic


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("match", "smplx", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    output = args.output.absolute()
    if output.exists():
        raise FileExistsError(output)

    evidence = Path(__file__).parent / "evidence"
    prior = json.loads((evidence / "consumer-migration.json").read_bytes())
    latest = json.loads((evidence / "latest-scene-arrays.json").read_bytes())
    baseline_sha = prior["training_preparation"]["prepared_sha256"]
    if latest["prepared_sha256"] != baseline_sha:
        raise ValueError("The published array comparison refers to a different preparation")

    prepared = output / "prepared"
    started = monotonic()
    subprocess.run(
        [
            sys.executable, "-m", "src.tasks.ball_refiner_3d.scripts.post_train", "prepare",
            "--match-directory", str(args.match.absolute()),
            "--manifest-sha256", prior["match_manifest_sha256"],
            "--checksums-sha256", prior["match_checksums_sha256"],
            "--smplx", str(args.smplx.absolute()),
            "--output", str(prepared),
        ],
        check=True,
    )
    prepare_seconds = monotonic() - started
    manifest = prepared / "inputs.json"
    manifest_sha = sha256_file(manifest)
    if manifest_sha != baseline_sha:
        raise ValueError(f"Prepared inputs.json differs from the recorded run: {manifest_sha}")
    dataset = PreparedDataset.load(prepared, manifest_sha, prior["match_manifest_sha256"])
    splits = {role: len(ids) for role, ids in dataset.inputs["splits"].items()}
    if splits != {"train": 47, "val": 11, "test": 11} or len(dataset.inputs["clips"]) != 69:
        raise ValueError("Expected 69 clips with the recorded 47/11/11 split")

    reference_labels = prior["training_preparation"]["reference_labels"]
    counts: Counter[str] = Counter()
    clip_hashes = {}
    written_bytes = manifest.stat().st_size
    for clip_id, row in sorted(dataset.inputs["clips"].items()):
        baseline = latest["clips"][clip_id]
        expected = {
            name: value["current_sha256"] for name, value in baseline["latest_arrays"].items()
        }
        expected["coverage"] = baseline["current_labels"]["coverage_sha256"]
        if clip_id in reference_labels:
            expected["reference_coverage"] = reference_labels[clip_id]["current"]["coverage_sha256"]
        archive = prepared / "clips" / row["path"]
        verify_file(archive, row["sha256"])
        with np.load(archive, allow_pickle=False) as arrays:
            digests = {name: sha256(arrays[name].tobytes()).hexdigest() for name in arrays.files}
        if digests != expected:
            raise ValueError(f"Prepared array hashes differ for {clip_id}")
        counts.update(digests.keys())
        clip_hashes[clip_id] = {"archive_sha256": row["sha256"], "arrays": digests}
        written_bytes += archive.stat().st_size

    if counts["reference_coverage"] != 6:
        raise ValueError("Expected six independent scoring arrays")
    write_json_atomic(output / "evidence.json", {
        "main_head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "match_manifest_sha256": prior["match_manifest_sha256"],
        "match_checksums_sha256": prior["match_checksums_sha256"],
        "prepared_inputs_sha256": manifest_sha,
        "source_array_record_sha256": sha256_file(evidence / "latest-scene-arrays.json"),
        "split_counts": splits,
        "compared_clips": len(clip_hashes),
        "array_counts": dict(counts),
        "prepare_seconds": round(prepare_seconds, 3),
        "elapsed_seconds": round(monotonic() - started, 3),
        "prepared_bytes": written_bytes,
        "clips": clip_hashes,
    })
    print(f"All {len(clip_hashes)} prepared archives and {counts.total()} array hashes match the record", flush=True)
    print(f"inputs.json SHA-256 {manifest_sha}; {written_bytes} prepared bytes", flush=True)


if __name__ == "__main__":
    main()
