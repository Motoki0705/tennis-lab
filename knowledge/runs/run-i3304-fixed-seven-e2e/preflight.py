"""Run the benchmark's production CLI input checks before any GPU model can start."""

from __future__ import annotations

import argparse
import json
import os
import runpy
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import torch
from e2e import ARMS, ROOT, invocation, read, runtime_inputs, write
from multiview import (
    ANNOTATION_RELATIVE_DIR,
    call_cli,
    parse_prefix_args,
    pose_arguments,
    pose_cli,
    prefix_selection,
    scene_cli,
    track_cli,
    tracking_arguments,
)

from src.tennis_scene.multiview_scene.configuration import MultiviewSceneConfig


class InputsChecked(Exception):
    """The CLI reached the first operation requiring fresh upstream artifacts."""


def check_cli(module, arguments: list[str], operation: str) -> None:
    with patch.object(module, operation, side_effect=InputsChecked):
        try:
            call_cli(module.main, arguments)
        except InputsChecked:
            return
    raise RuntimeError(f"Preflight did not reach {module.__name__}.{operation}")


def require_disjoint(a: Path, b: Path) -> None:
    first, second = a.resolve(), b.resolve()
    if first.is_relative_to(second) or second.is_relative_to(first):
        raise ValueError(f"Input and output paths overlap: {first}, {second}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=ARMS)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--verify-standard", action="store_true")
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError(
            "Multiview preflight requires CUDA_VISIBLE_DEVICES to be empty"
        )
    plan, invocations = runtime_inputs()
    prepared = invocations[args.arm]
    if Path.cwd() != Path(prepared["cwd"]):
        raise ValueError(f"Preflight is running from the wrong checkout for {args.arm}")
    case = ROOT / args.arm
    prefix_command, _ = invocation(plan, args.arm, "multiview-prefix", prepared)
    prefix_args = parse_prefix_args(prefix_command[3:])
    inputs = read(prefix_args.pins)
    manifest, records = prefix_selection(prefix_args, inputs)
    if [record.clip_id for record in records] != plan["clip_order"]:
        raise ValueError(
            "Multiview prefix does not select the exact standard clip order"
        )
    configured = read(case / "resolved-config.json")
    if args.verify_standard:
        # Use the worktree alias to preserve the preparation script's repository root.
        prepare = (
            Path(invocations["after"]["cwd"]) / "outputs" / ROOT.name / "prepare.py"
        )
        standard_receipt = args.receipt.with_name("standard-inputs.json")
        runpy.run_path(str(prepare))["verify"](args.arm, standard_receipt)
        if read(standard_receipt) != configured:
            raise ValueError("Standard GPU configuration changed since preflight")
    progress_document = {
        "pipeline_config_yaml": json.dumps(configured["pipeline"]),
        "clips": {record.clip_id: {"status": "generated"} for record in records},
    }
    config = MultiviewSceneConfig.from_batch_yaml(
        progress_document["pipeline_config_yaml"]
    )
    if asdict(config.player_placement) != configured["placement"]:
        raise ValueError(
            "Multiview placement differs from the pinned standard configuration"
        )

    # Exercise the real CLI boundaries using their prospective paths. Missing stores
    # contain only placeholders created here and are removed before the GPU leg.
    created: set[Path] = set()
    with ExitStack() as cleanup:

        def placeholder(path: Path) -> None:
            if path in created or path == case:
                return
            if not path.is_relative_to(case):
                raise ValueError(f"Preflight path is outside the private case: {path}")
            placeholder(path.parent)
            path.mkdir()
            created.add(path)
            cleanup.callback(path.rmdir)

        prefix = prefix_args.output
        dataset = prefix / "dataset"
        placeholder(dataset)
        fixture_manifest = dataset / "dataset.json"
        fixture_manifest.write_text(json.dumps(manifest), encoding="utf-8")
        cleanup.callback(fixture_manifest.unlink)
        for record in records:
            observation_store = dataset / record.path / ANNOTATION_RELATIVE_DIR
            candidates = prefix / "candidates" / record.clip_id
            tracks = prefix / "tracks" / record.clip_id
            placeholder(observation_store)
            placeholder(candidates)
            placeholder(tracks)
            require_disjoint(observation_store, candidates)
            require_disjoint(observation_store, tracks)
            require_disjoint(candidates, tracks)
            check_cli(
                pose_cli,
                pose_arguments(
                    prefix_args,
                    observation_store,
                    candidates,
                    inputs["ball_side_digest"],
                ),
                "read_saved_inputs",
            )
            check_cli(
                track_cli,
                tracking_arguments(observation_store, candidates, tracks),
                "track_store",
            )

        progress = case / "progress/input-preflight/progress.json"
        placeholder(progress.parent)
        progress.write_text(json.dumps(progress_document), encoding="utf-8")
        cleanup.callback(progress.unlink)
        # For the outside-queue CPU verification, exercise the run parser's queue
        # argument checks and always stop at its first output lock.
        with patch.dict(
            os.environ,
            {
                "TENNIS_RUN_ID": os.environ.get("TENNIS_RUN_ID", "i3304-preflight"),
                "TENNIS_GPU_RESOURCE": os.environ.get("TENNIS_GPU_RESOURCE", "all"),
            },
        ):
            for phase in ("multiview-prepare", "multiview-run"):
                command, _ = invocation(plan, args.arm, phase, prepared)
                check_cli(scene_cli, command[3:], "clip_store_lock")

    runtime_inputs()
    if torch.cuda.is_initialized():
        raise RuntimeError("CUDA initialized during multiview preflight")
    receipt = {
        "arm": args.arm,
        "head": prepared["head"],
        "status": "passed",
        "standard_checked": args.verify_standard,
        "checks": {
            "multiview_pose": len(records),
            "multiview_tracking": len(records),
            "multiview_prepare": len(records),
            "multiview_run": len(records),
        },
        "scope": "production CLI paths, roots, clip selection and settings",
        "deferred": "Fresh artifact payloads and lineage are validated by the production stages after their producers run",
        "cuda_initialized": False,
    }
    write(args.receipt, receipt)
    print(json.dumps(receipt, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
