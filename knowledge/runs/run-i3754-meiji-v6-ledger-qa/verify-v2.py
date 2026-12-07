"""Run the archived v2 generator and check all saved files byte for byte."""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
from pathlib import Path

from src.tasks.event_vlm.db_qa.__main__ import _cmd_generate, build_parser

MANIFEST_PINS = {
    "fd08fc5f534641aed718674f9744ab88d775a05720cca2e3f3fa6c6b63b5b20b",
    "7b056ed526a2ec1d7714d02d80d18d2d6fa35af380e0780d708f12bcc8629155",
}


def verify(snapshot: Path, archive: Path, output: Path) -> None:
    if output.exists():
        raise FileExistsError(output)
    manifest_bytes = (archive / "manifest.json").read_bytes()
    if sha256(manifest_bytes).hexdigest() not in MANIFEST_PINS:
        raise ValueError("Unexpected legacy V6 QA manifest SHA-256")
    manifest = json.loads(manifest_bytes)
    report = json.loads((archive / "sampling_report.json").read_bytes())
    _cmd_generate(
        build_parser().parse_args(
            [
                "generate",
                "--snapshot",
                str(snapshot),
                "--output",
                str(output),
                "--gt-release-sha256",
                manifest["gt_release_sha256"],
                "--camera-seed",
                str(manifest["camera_seed"]),
                "--min-cameras",
                str(manifest["min_cameras"]),
                "--max-cameras",
                str(manifest["max_cameras"]),
                "--token-budget-max",
                str(manifest["token_budget_max"]),
                "--sample-seed",
                str(report["seed"]),
                "--sample-rounds",
                str(report["rounds"]),
                "--max-per-bucket",
                str(report["max_per_bucket"]),
                "--max-per-question-type",
                str(report["max_per_question_type"]),
            ]
        )
    )
    for file in (*manifest["files_sha256"], "manifest.json"):
        if (archive / file).read_bytes() != (output / file).read_bytes():
            raise ValueError(f"Archived file differs: {file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    verify(args.snapshot, args.archive, args.output)
