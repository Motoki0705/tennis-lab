"""Run the readiness stages in separate processes and publish their checkpoints."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from time import monotonic
from typing import Any

from src.tasks.event_vlm.rl.provenance import round_lock
from src.utils.io import load_json_if_exists, write_json_atomic

from .records import GENERATION_PROFILE_V1

MODULE = "src.tasks.event_vlm.rl_readiness"


def run_pipeline(
    *,
    manifest_path: Path,
    dataset: Path,
    inputs_root: Path,
    db_qa_jsonl: Path,
    db_qa_bundle: Path,
    cache: Path,
    checkpoint: Path | None,
    expected_model_files_sha256: str | None,
    output: Path,
    split: str,
    subset: str,
    seed: int,
    question_batch_size: int,
    position_chunk_size: int,
    vocab_chunk_size: int,
    verify_direct: bool,
    generation_python: Path | None,
    drive_output: str | None,
    generation_profile: str = GENERATION_PROFILE_V1,
) -> dict[str, Any]:
    common = [
        "--dataset",
        str(dataset),
        "--inputs",
        str(inputs_root),
        "--db-qa-jsonl",
        str(db_qa_jsonl),
        "--db-qa-bundle",
        str(db_qa_bundle),
        "--cache",
        str(cache),
    ]
    if checkpoint is not None:
        common += ["--checkpoint", str(checkpoint)]
    if expected_model_files_sha256 is not None:
        common += ["--expected-model-files-sha256", expected_model_files_sha256]

    generation = output / "generation"
    entropy = output / "entropy"
    scored = output / "scored"
    manifest = output / "val_manifest.json"
    stats = output / "pipeline_metrics.json"
    steps = (
        (
            "generation",
            generation_python or sys.executable,
            "generate",
            [
                *common,
                "--output",
                str(generation),
                "--split",
                split,
                "--subset",
                subset,
                "--seed",
                str(seed),
                "--question-batch-size",
                str(question_batch_size),
                "--generation-profile",
                generation_profile,
            ],
        ),
        (
            "entropy",
            sys.executable,
            "token-entropy",
            [
                *common,
                "--generation-dir",
                str(generation),
                "--manifest",
                str(manifest),
                "--output",
                str(entropy),
                "--resume",
                "--position-chunk-size",
                str(position_chunk_size),
                "--vocab-chunk-size",
                str(vocab_chunk_size),
                *(["--verify-direct"] if verify_direct else []),
            ],
        ),
        (
            "scoring",
            sys.executable,
            "score",
            [
                "--run-dir",
                str(generation),
                "--manifest",
                str(manifest),
                "--a1-dataset",
                str(dataset),
                "--db-qa-jsonl",
                str(db_qa_jsonl),
                "--entropy-dir",
                str(entropy),
                "--output-dir",
                str(scored),
                "--resume",
            ],
        ),
    )
    with round_lock(output / ".pipeline.lock"):
        pinned = manifest_path.read_bytes()
        if manifest.exists():
            if manifest.read_bytes() != pinned:
                raise ValueError(
                    "Saved pipeline val manifest differs from this checkout"
                )
        else:
            temporary = manifest.with_suffix(".tmp")
            temporary.write_bytes(pinned)
            temporary.replace(manifest)

        history: dict[str, Any] = load_json_if_exists(
            stats, {"schema_version": 1, "attempts": []}
        )
        attempt: dict[str, Any] = {}
        history["attempts"].append(attempt)
        for stage, python, command, args in steps:
            env = (
                dict(os.environ, CUDA_VISIBLE_DEVICES="")
                if stage == "scoring"
                else None
            )
            started = monotonic()
            process = subprocess.run(
                [str(python), "-m", MODULE, command, *args], env=env
            )
            attempt[stage] = {
                "wall_seconds": monotonic() - started,
                "exit_code": process.returncode,
            }
            write_json_atomic(stats, history)
            process.check_returncode()
            if drive_output is not None:
                subprocess.run(
                    [
                        "rclone",
                        "copy",
                        "--checksum",
                        "--no-traverse",
                        "--exclude",
                        "*.lock",
                        str(output),
                        drive_output,
                    ],
                    check=True,
                )
    return history
