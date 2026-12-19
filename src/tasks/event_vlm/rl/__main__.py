"""CLI entry point for Event VLM thinking-mode GRPO training and adapter merging."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.utils.configuration import (
    BoundaryPathField,
    NonHydraPathBoundary,
    PathContractError,
    PathDirection,
    PathKind,
    PathResolver,
    PathRole,
    RuntimePathRoots,
)
from src.utils.paths import PROJECT_ROOT

from . import m2_5120_meiji
from .config import GrpoConfig
from .model import merge_rl_adapter
from .rollout_vllm import generate_round_rollouts_vllm
from .runner import plan_grpo_round, sync_grpo_drive, train_grpo, train_grpo_round

# The configuration catalog reads these declarations directly from source.
PATH_BOUNDARY = NonHydraPathBoundary(
    name="event_vlm.rl",
    fields=(
        BoundaryPathField(
            "config",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.FILE,
            required=False,
            must_exist=True,
            allow_role_root=True,
        ),
        BoundaryPathField(
            "prepared_inputs",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            required=False,
            must_exist=True,
            allow_role_root=True,
        ),
        BoundaryPathField(
            "inputs",
            PathRole.DATA,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            required=False,
            must_exist=True,
            allow_role_root=True,
        ),
        BoundaryPathField(
            "db_qa_jsonl",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.FILE,
            required=False,
            must_exist=True,
            allow_role_root=True,
        ),
        BoundaryPathField(
            "db_qa_bundle",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            required=False,
            must_exist=True,
            allow_role_root=True,
        ),
        BoundaryPathField(
            "cache",
            PathRole.CACHE,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            required=False,
            must_exist=True,
            allow_role_root=True,
        ),
        BoundaryPathField(
            "base_checkpoint",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            required=False,
            must_exist=True,
            allow_role_root=True,
        ),
        BoundaryPathField(
            "adapter",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            required=False,
            must_exist=True,
            allow_role_root=True,
        ),
        BoundaryPathField(
            "plan_file",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.FILE,
            required=False,
            must_exist=True,
            allow_role_root=True,
        ),
        BoundaryPathField(
            "rollouts",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.FILE,
            required=False,
            must_exist=True,
            allow_role_root=True,
        ),
        BoundaryPathField(
            "resume",
            PathRole.CHECKPOINT,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            required=False,
            must_exist=True,
            allow_role_root=True,
        ),
        BoundaryPathField(
            "checkpoint",
            PathRole.CHECKPOINT,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            required=False,
            must_exist=True,
            allow_role_root=True,
        ),
        BoundaryPathField(
            "output",
            PathRole.OUTPUT,
            PathDirection.OUTPUT,
            PathKind.DIRECTORY,
            required=False,
            allow_role_root=True,
        ),
        BoundaryPathField(
            "run_dir",
            PathRole.OUTPUT,
            PathDirection.OUTPUT,
            PathKind.DIRECTORY,
            required=False,
            allow_role_root=True,
        ),
        BoundaryPathField(
            "assets",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            required=False,
            must_exist=True,
            allow_role_root=True,
        ),
    ),
)


def _project_path(value: str) -> Path:
    root: Path = PROJECT_ROOT
    return (root / Path(value).expanduser()).resolve()


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.tasks.event_vlm.rl",
        description="Thinking-mode GRPO training and adapter merging for Event VLM.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    train_p = sub.add_parser(
        "train", help="Run thinking-mode GRPO on mixed train inputs."
    )
    train_p.add_argument("--config", type=_project_path, required=True)
    train_p.add_argument("--prepared-inputs", type=_project_path, required=True)
    train_p.add_argument("--prepared-sha256", type=str, required=True)
    train_p.add_argument(
        "--inputs", type=_project_path, required=True, help="A1 train release root"
    )
    train_p.add_argument("--manifest-sha256", type=str, required=True)
    train_p.add_argument("--db-qa-jsonl", type=_project_path, required=True)
    train_p.add_argument("--cache", type=_project_path, required=True)
    train_p.add_argument(
        "--base-checkpoint",
        type=_project_path,
        default=None,
        help="Optional merged SFT checkpoint (omit for untrained base model).",
    )
    train_p.add_argument("--resume", type=_project_path, default=None)
    train_p.add_argument("--output", type=_project_path, required=True)
    train_p.add_argument("--drive-output", type=str, default=None)
    train_p.add_argument("--commit", type=str, required=True)
    train_p.add_argument("--segment-seconds", type=int, default=36000)
    train_p.add_argument("--smoke-examples", type=int, default=None)
    train_p.add_argument("--stop-after-step", type=int, default=None)
    train_p.add_argument(
        "--checkpointing",
        choices=("none", "alternate", "full"),
        default="alternate",
    )
    train_p.add_argument(
        "--attention",
        choices=("flash_attention_2", "sdpa", "eager"),
        default="flash_attention_2",
    )
    train_p.add_argument("--reference-kernels", action="store_true")
    train_p.add_argument("--sample-log-every", type=int, default=10)

    merge_p = sub.add_parser(
        "merge-adapter", help="Merge a verified GRPO LoRA checkpoint into BF16 weights."
    )
    merge_p.add_argument("--model", type=str, required=True)
    merge_p.add_argument("--cache", type=_project_path, required=True)
    merge_p.add_argument("--base-checkpoint", type=_project_path, default=None)
    merge_p.add_argument("--checkpoint", type=_project_path, required=True)
    merge_p.add_argument("--checkpoint-sha256", type=str, required=True)
    merge_p.add_argument("--output", type=_project_path, required=True)

    plan_p = sub.add_parser(
        "plan-round",
        help="Write the next deterministic chunked GRPO round plan JSON.",
    )
    plan_p.add_argument("--config", type=_project_path, required=True)
    plan_p.add_argument("--prepared-inputs", type=_project_path, required=True)
    plan_p.add_argument("--prepared-sha256", type=str, required=True)
    plan_p.add_argument("--inputs", type=_project_path, required=True)
    plan_p.add_argument("--manifest-sha256", type=str, required=True)
    plan_p.add_argument("--db-qa-jsonl", type=_project_path, required=True)
    plan_p.add_argument("--db-qa-bundle-sha256", type=str, required=True)
    plan_p.add_argument("--cache", type=_project_path, required=True)
    plan_p.add_argument("--base-checkpoint", type=_project_path, default=None)
    plan_p.add_argument("--camera-seed", type=int, default=None)
    plan_p.add_argument("--output", type=_project_path, required=True)
    plan_p.add_argument("--smoke-examples", type=int, default=None)
    plan_p.add_argument("--max-rounds", type=int, default=None)
    plan_p.add_argument("--max-epochs", type=int, default=None)

    rollout_p = sub.add_parser(
        "rollout-vllm",
        help="Generate chunked GRPO rollouts for one planned round via vLLM.",
    )
    rollout_p.add_argument("--config", type=_project_path, required=True)
    rollout_p.add_argument("--prepared-inputs", type=_project_path, required=True)
    rollout_p.add_argument("--prepared-sha256", type=str, required=True)
    rollout_p.add_argument("--inputs", type=_project_path, required=True)
    rollout_p.add_argument("--manifest-sha256", type=str, required=True)
    rollout_p.add_argument("--db-qa-jsonl", type=_project_path, required=True)
    rollout_p.add_argument("--db-qa-bundle", type=_project_path, required=True)
    rollout_p.add_argument("--db-qa-bundle-sha256", type=str, required=True)
    rollout_p.add_argument("--allow-repacked-v2-bundle", action="store_true")
    rollout_p.add_argument("--cache", type=_project_path, required=True)
    rollout_p.add_argument("--base-checkpoint", type=_project_path, default=None)
    rollout_p.add_argument("--adapter", type=_project_path, default=None)
    rollout_p.add_argument("--plan-file", "--plan", type=_project_path, required=True)
    rollout_p.add_argument("--output", type=_project_path, required=True)
    rollout_p.add_argument("--camera-seed", type=int, default=None)
    rollout_p.add_argument("--round-index", type=int, default=None)
    rollout_p.add_argument("--batch-size", type=int, default=32)
    rollout_p.add_argument("--max-num-batched-tokens", type=int, default=32768)

    round_p = sub.add_parser(
        "train-round",
        help="Run precomputed multi-PPO-epoch GRPO update for one vLLM rollout round.",
    )
    round_p.add_argument("--config", type=_project_path, required=True)
    round_p.add_argument("--prepared-inputs", type=_project_path, required=True)
    round_p.add_argument("--prepared-sha256", type=str, required=True)
    round_p.add_argument("--inputs", type=_project_path, required=True)
    round_p.add_argument("--manifest-sha256", type=str, required=True)
    round_p.add_argument("--db-qa-jsonl", type=_project_path, required=True)
    round_p.add_argument("--cache", type=_project_path, required=True)
    round_p.add_argument("--base-checkpoint", type=_project_path, default=None)
    round_p.add_argument("--plan-file", type=_project_path, required=True)
    round_p.add_argument("--rollouts", type=_project_path, required=True)
    round_p.add_argument("--output", type=_project_path, required=True)
    round_p.add_argument("--drive-output", type=str, default=None)
    round_p.add_argument("--commit", type=str, required=True)
    round_p.add_argument(
        "--checkpointing",
        choices=("none", "alternate", "full"),
        default="alternate",
    )
    round_p.add_argument(
        "--attention",
        choices=("flash_attention_2", "sdpa", "eager"),
        default="flash_attention_2",
    )
    round_p.add_argument("--reference-kernels", action="store_true")
    round_p.add_argument("--sample-log-every", type=int, default=8)
    round_p.add_argument("--drive-sync-every-rounds", type=int, default=2)

    sync_p = sub.add_parser(
        "sync-drive", help="Verify and resend the latest completed round checkpoint."
    )
    sync_p.add_argument("--run-dir", type=_project_path, required=True)
    sync_p.add_argument(
        "--remote-dir", type=str, required=True, help="rclone remote:path"
    )
    sync_p.add_argument(
        "--round-index", type=int, help="Expected latest completed round (zero-based)"
    )

    experiment = sub.add_parser(
        "meiji-4451", help="Prepare, restore or verify the 5120-token GRPO run."
    )
    stages = experiment.add_subparsers(dest="stage", required=True)
    preparation = stages.add_parser("prepare")
    preparation.add_argument("--assets", type=_project_path, required=True)
    preparation.add_argument("--output", type=_project_path, required=True)
    restoration = stages.add_parser("restore")
    restoration.add_argument("--remote-dir", required=True)
    restoration.add_argument("--output", type=_project_path, required=True)
    verification = stages.add_parser("verify")
    verification.add_argument("--output", type=_project_path, required=True)
    verification.add_argument("--mode", choices=("pilot", "train"), required=True)
    verification.add_argument("--cache", type=_project_path, required=True)

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = _build_parser()
    args = parser.parse_args(argv)
    values = {
        name: value for name, value in vars(args).items() if isinstance(value, Path)
    }
    output = values.get("output", values.get("run_dir"))
    input_root = values.get("inputs")
    cache_root = values.get("cache")
    try:
        roots = RuntimePathRoots(
            project_root=PROJECT_ROOT,
            data_root=input_root if input_root is not None else PROJECT_ROOT,
            checkpoint_root=values.get(
                "resume", values.get("checkpoint", PROJECT_ROOT)
            ),
            artifact_root=PROJECT_ROOT,
            output_root=output.parent if output is not None else PROJECT_ROOT,
            cache_root=cache_root if cache_root is not None else PROJECT_ROOT,
            external_asset_root=PROJECT_ROOT,
        )
        paths = PATH_BOUNDARY.validate(
            values, resolver=PathResolver(roots), independent_artifact_inputs=True
        )
    except PathContractError as exc:
        parser.error(str(exc))

    if args.command == "train":
        cfg = GrpoConfig.load(paths.declared("config").path)
        train_grpo(
            cfg=cfg,
            prepared_root=paths.declared("prepared_inputs").path,
            prepared_sha256=args.prepared_sha256,
            a1_data_root=paths.declared("inputs").path,
            a1_manifest_sha256=args.manifest_sha256,
            db_qa_jsonl=paths.declared("db_qa_jsonl").path,
            cache=paths.declared("cache").path,
            base_checkpoint=(
                paths.declared("base_checkpoint").path
                if "base_checkpoint" in paths
                else None
            ),
            output=paths.declared("output").path,
            commit=args.commit,
            resume=paths.declared("resume").path if "resume" in paths else None,
            drive_output=args.drive_output,
            segment_seconds=args.segment_seconds,
            smoke_examples=args.smoke_examples,
            stop_after_step=args.stop_after_step,
            checkpointing=args.checkpointing,
            attention=args.attention,
            reference_kernels=args.reference_kernels,
            sample_log_every=args.sample_log_every,
        )
        return

    if args.command == "merge-adapter":
        merge_rl_adapter(
            model=args.model,
            cache=paths.declared("cache").path,
            base_checkpoint=(
                paths.declared("base_checkpoint").path
                if "base_checkpoint" in paths
                else None
            ),
            checkpoint=paths.declared("checkpoint").path,
            checkpoint_sha256=args.checkpoint_sha256,
            output=paths.declared("output").path,
        )
        return

    if args.command == "sync-drive":
        state = sync_grpo_drive(
            run_dir=paths.declared("run_dir").path,
            remote_dir=args.remote_dir,
            round_index=args.round_index,
        )
        print(json.dumps(state, ensure_ascii=False))
        return

    if args.command == "meiji-4451":
        destination = paths.declared("output").path
        if args.stage == "prepare":
            receipt = m2_5120_meiji.prepare(paths.declared("assets").path, destination)
            print(json.dumps(receipt, ensure_ascii=False))
        elif args.stage == "restore":
            m2_5120_meiji.restore(args.remote_dir, destination)
        else:
            m2_5120_meiji.verify(destination, args.mode, paths.declared("cache").path)
        return

    if args.command == "plan-round":
        cfg = GrpoConfig.load(paths.declared("config").path)
        plan = plan_grpo_round(
            cfg=cfg,
            prepared_root=paths.declared("prepared_inputs").path,
            prepared_sha256=args.prepared_sha256,
            a1_data_root=paths.declared("inputs").path,
            a1_manifest_sha256=args.manifest_sha256,
            db_qa_jsonl=paths.declared("db_qa_jsonl").path,
            db_qa_bundle_sha256=args.db_qa_bundle_sha256,
            cache=paths.declared("cache").path,
            base_checkpoint=(
                paths.declared("base_checkpoint").path
                if "base_checkpoint" in paths
                else None
            ),
            output=paths.declared("output").path,
            smoke_examples=args.smoke_examples,
            camera_seed=args.camera_seed,
            max_rounds=args.max_rounds,
            max_epochs=args.max_epochs,
        )
        print(json.dumps(plan, ensure_ascii=False))
        return

    if args.command == "rollout-vllm":
        cfg = GrpoConfig.load(paths.declared("config").path)
        stats = generate_round_rollouts_vllm(
            cfg=cfg,
            prepared_root=paths.declared("prepared_inputs").path,
            prepared_sha256=args.prepared_sha256,
            a1_data_root=paths.declared("inputs").path,
            a1_manifest_sha256=args.manifest_sha256,
            db_qa_jsonl=paths.declared("db_qa_jsonl").path,
            db_qa_bundle_dir=paths.declared("db_qa_bundle").path,
            db_qa_bundle_sha256=args.db_qa_bundle_sha256,
            cache=paths.declared("cache").path,
            base_checkpoint=(
                paths.declared("base_checkpoint").path
                if "base_checkpoint" in paths
                else None
            ),
            adapter_dir=paths.declared("adapter").path if "adapter" in paths else None,
            plan_file=paths.declared("plan_file").path,
            output_dir=paths.declared("output").path,
            camera_seed=args.camera_seed,
            round_index=args.round_index,
            allow_repacked_v2_bundle=args.allow_repacked_v2_bundle,
            batch_size=args.batch_size,
            max_num_batched_tokens=args.max_num_batched_tokens,
        )
        print(json.dumps(stats, ensure_ascii=False))
        return

    if args.command == "train-round":
        cfg = GrpoConfig.load(paths.declared("config").path)
        state = train_grpo_round(
            cfg=cfg,
            prepared_root=paths.declared("prepared_inputs").path,
            prepared_sha256=args.prepared_sha256,
            a1_data_root=paths.declared("inputs").path,
            a1_manifest_sha256=args.manifest_sha256,
            db_qa_jsonl=paths.declared("db_qa_jsonl").path,
            cache=paths.declared("cache").path,
            base_checkpoint=(
                paths.declared("base_checkpoint").path
                if "base_checkpoint" in paths
                else None
            ),
            output=paths.declared("output").path,
            plan_file=paths.declared("plan_file").path,
            rollouts_file=paths.declared("rollouts").path,
            commit=args.commit,
            drive_output=args.drive_output,
            checkpointing=args.checkpointing,
            attention=args.attention,
            reference_kernels=args.reference_kernels,
            sample_log_every=args.sample_log_every,
            drive_sync_every_rounds=args.drive_sync_every_rounds,
        )
        print(json.dumps(state, ensure_ascii=False))
        return

    raise ValueError(f"Unsupported command: {args.command}")


if __name__ == "__main__":
    main()
