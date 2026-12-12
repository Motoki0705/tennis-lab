"""Input preparation and checkpoint verification for the #4451 LSF run."""

from __future__ import annotations

import argparse
import json
import os
import re
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from src.tasks.event_vlm.db_qa.bundle import repack_pinned_v1_train_bundle
from src.tasks.event_vlm.evaluation.model_files import (
    directory_files_sha256,
    model_file_digests,
    model_snapshot,
    model_source,
)
from src.tasks.event_vlm.sft.training.checkpoint import (
    ADAPTER_CONFIG,
    ADAPTER_WEIGHTS,
    STATE,
    read_checkpoint,
)
from src.utils.artifact_store.rclone import RcloneArtifactStore
from src.utils.inference_benchmark_inputs import read_pinned_json
from src.utils.io import read_jsonl, write_json_atomic, write_jsonl

from .dataset import load_mixed_prompt_sources
from .round_metrics import ROUND_METRICS

PREPARED_SHA256 = "ec7bc09fc75d7ee96f03f268b5e561e8e111ca40895f5093214e23c25c72a20b"
A1_SHA256 = "ae2169b18666453fc0c76302764f22f1b6039092bac640641fe9a31b28cc6db3"
DB_QA_V1_SHA256 = "31a20baaa86ee483b4064d29ae725280c8c29be56e06b1a99d3ab6c5d646ac1a"
BASE_DIRECTORY_SHA256 = (
    "32d9bd6a09db81c1d0dd90f81ad4aaba57d4b501ffc27b971955780fbbe832f5"
)


def prepare(assets: Path, bundle: Path, output: Path) -> None:
    prepared = assets / "inputs/m2-mixed-3696-prepared"
    db_qa = assets / "inputs/mixed-3696"
    manifest = read_pinned_json(prepared / "tool_call/manifest.json", PREPARED_SHA256)
    counts = Counter(row["source_kind"] for row in manifest["metadata"])
    if counts != {"web_a1": 2446, "meiji_a1_multicam": 903, "db_qa": 1698}:
        raise ValueError(f"Unexpected number of mixed train examples: {counts}")
    if manifest["db_qa_bundle_sha256"] != DB_QA_V1_SHA256:
        raise ValueError("The prepared cache differs from the pinned #4018 v1 bundle")
    sources = load_mixed_prompt_sources(
        manifest=manifest,
        a1_data_root=assets / "inputs/train",
        a1_manifest_sha256=A1_SHA256,
        db_qa_jsonl=db_qa / "db_qa_dataset/train_balanced.jsonl",
    )
    base = assets / "preparation/mixed-3696/merged/epoch-03"
    model_source(
        model_snapshot(assets / "cache/hf", "M2"),
        base,
        model="M2",
        expected_model_files_sha256=BASE_DIRECTORY_SHA256,
    )
    receipt = repack_pinned_v1_train_bundle(
        list(sources.db_qa_by_id.values()),
        db_qa / "db_qa_train_bundle",
        DB_QA_V1_SHA256,
        bundle,
    )
    write_json_atomic(
        output,
        {
            "schema_version": 1,
            "train_counts": dict(counts),
            "prepared_sha256": PREPARED_SHA256,
            "a1_manifest_sha256": A1_SHA256,
            "db_qa_jsonl_sha256": manifest["db_qa_jsonl_sha256"],
            "db_qa_v1_bundle_sha256": DB_QA_V1_SHA256,
            "db_qa_v2_bundle_sha256": receipt["manifest_sha256"],
            "db_qa_unique_variants": receipt["unique_variants"],
            "base_model_directory_sha256": BASE_DIRECTORY_SHA256,
        },
    )


def _checkpoint_name(state: dict[str, Any]) -> str:
    if state["schema_version"] != "event_vlm.grpo_round_state.v1":
        raise ValueError("Unsupported GRPO round state")
    name = Path(state["latest_checkpoint"]).name
    if not re.fullmatch(r"(?:epoch-[0-9]{2}|round-[0-9]{4})", name):
        raise ValueError(f"Invalid GRPO checkpoint name: {name}")
    return name


def _verify_checkpoint(
    output: Path, state: dict[str, Any], checkpoint: Path
) -> dict[str, Any]:
    info: dict[str, Any] = read_pinned_json(
        checkpoint / "checkpoint.json", state["latest_checkpoint_sha256"]
    )
    run = json.loads((output / "run.json").read_bytes())
    progress = read_checkpoint(checkpoint, run["identity"])
    if progress["step"] != state["latest_step"]:
        raise ValueError("GRPO checkpoint step differs from the saved round state")
    return info


def restore(remote: str, output: Path) -> None:
    """Restore the last published round into a new meiji-ia attempt."""
    if (output / "round_state.json").exists():
        raise FileExistsError(output / "round_state.json")
    remote_name, _, remote_root = remote.partition(":")
    with TemporaryDirectory(dir=output) as temporary:
        stage = Path(temporary)
        store = RcloneArtifactStore(
            stage,
            remote=remote_name,
            remote_root=remote_root,
            config_path=Path(os.environ["RCLONE_CONFIG"]),
            timeout_seconds=600,
        )
        store.fetch_file(stage / "round_state.json")
        state = json.loads((stage / "round_state.json").read_bytes())
        if (
            state.get("drive_synced") is not True
            or state.get("drive_remote_dir") != remote
        ):
            raise ValueError("GRPO resume pointer must come from a verified Drive run")
        name = _checkpoint_name(state)
        checkpoint = stage / "checkpoints" / name
        for filename in (ADAPTER_CONFIG, ADAPTER_WEIGHTS, STATE, "checkpoint.json"):
            store.fetch_file(checkpoint / filename)
        for filename in ("run.json", ROUND_METRICS, "updates.jsonl"):
            store.fetch_file(stage / filename)
        _verify_checkpoint(stage, state, checkpoint)
        rounds = [
            row
            for row in read_jsonl(stage / ROUND_METRICS)
            if row["round_number"] <= state["completed_rounds"]
        ]
        if (
            not rounds
            or [row["round_number"] for row in rounds]
            != list(range(1, state["completed_rounds"] + 1))
            or rounds[-1]["step_end"] != state["latest_step"]
        ):
            raise ValueError("Incomplete GRPO round metrics for the resume pointer")
        updates = [
            row
            for row in read_jsonl(stage / "updates.jsonl")
            if row["step"] <= state["latest_step"]
        ]
        write_jsonl(output / ROUND_METRICS, rounds)
        write_jsonl(output / "updates.jsonl", updates)
        (stage / "run.json").rename(output / "run.json")
        target = output / "checkpoints" / name
        target.parent.mkdir()
        checkpoint.rename(target)
        state.update(
            latest_checkpoint=str(target),
            latest_adapter=str(target / "adapter"),
            drive_synced=False,
            drive_remote_dir=None,
        )
        write_json_atomic(output / "round_state.json", state)


def verify(output: Path, mode: str, cache: Path) -> None:
    import torch
    from safetensors.torch import load_file
    from transformers import AutoModelForImageTextToText

    expected_rounds, expected_steps, expected_epoch = (
        (2, 12, 2) if mode == "pilot" else (20, 632, 1)
    )
    state = json.loads((output / "round_state.json").read_bytes())
    name = _checkpoint_name(state)
    checkpoint = output / "checkpoints" / name
    if (
        state["completed_rounds"] != expected_rounds
        or state["latest_step"] != expected_steps
        or state["latest_epoch_completed"] != expected_epoch
        or name != f"epoch-{expected_epoch:02d}"
    ):
        raise ValueError(f"Unexpected final checkpoint boundary for {mode}")
    info = _verify_checkpoint(output, state, checkpoint)
    metrics = read_jsonl(output / ROUND_METRICS)
    if [row["round_number"] for row in metrics] != list(range(1, expected_rounds + 1)):
        raise ValueError(f"Incomplete round metrics for {mode}")
    if mode == "pilot" and any(
        row["optimizer_steps"] < 1 or row["kl_mean"] is None for row in metrics
    ):
        raise ValueError("Each pilot round must have active optimizer updates")
    weights = load_file(checkpoint / ADAPTER_WEIGHTS, device="cpu")
    if not weights or not all(
        bool(torch.isfinite(tensor).all()) for tensor in weights.values()
    ):
        raise ValueError("The final GRPO adapter is empty or has non-finite parameters")
    verification = {
        "schema_version": 1,
        "rounds": expected_rounds,
        "steps": expected_steps,
        "epoch": expected_epoch,
        "checkpoint_json_sha256": state["latest_checkpoint_sha256"],
        "checkpoint_files": info["files"],
        "adapter_directory_sha256": directory_files_sha256(checkpoint / "adapter"),
        "adapter_tensors_loaded": len(weights),
    }
    if mode == "train":
        merged = output / "merged" / name
        model_source(model_snapshot(cache, "M2"), merged, model="M2")
        model = AutoModelForImageTextToText.from_pretrained(
            merged, dtype=torch.bfloat16, local_files_only=True, use_safetensors=True
        )
        verification.update(
            merged_directory_sha256=directory_files_sha256(merged),
            merged_files=model_file_digests(merged),
            merged_parameters_loaded=sum(p.numel() for p in model.parameters()),
        )
    write_json_atomic(output / "load_verification.json", verification)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    preparation = commands.add_parser("prepare")
    preparation.add_argument("assets", type=Path)
    preparation.add_argument("bundle", type=Path)
    preparation.add_argument("receipt", type=Path)
    restoration = commands.add_parser("restore")
    restoration.add_argument("remote")
    restoration.add_argument("output", type=Path)
    verification = commands.add_parser("verify")
    verification.add_argument("output", type=Path)
    verification.add_argument("mode", choices=("pilot", "train"))
    verification.add_argument("cache", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.assets, args.bundle, args.receipt)
    elif args.command == "restore":
        restore(args.remote, args.output)
    else:
        verify(args.output, args.mode, args.cache)


if __name__ == "__main__":
    main()
