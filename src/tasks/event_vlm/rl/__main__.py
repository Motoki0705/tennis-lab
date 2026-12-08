"""CLI entry point for Event VLM thinking-mode GRPO training and adapter merging."""

from __future__ import annotations

import argparse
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

from .config import GrpoConfig
from .model import merge_rl_adapter
from .runner import train_grpo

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
            required=True,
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

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = _build_parser()
    args = parser.parse_args(argv)
    values = {
        name: value for name, value in vars(args).items() if isinstance(value, Path)
    }
    output = values.get("output")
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

    raise ValueError(f"Unsupported command: {args.command}")


if __name__ == "__main__":
    main()
