"""Prepare the fixed Event VLM SFT dataset and fine-tune M4."""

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
from src.utils.io import write_json_atomic
from src.utils.paths import PROJECT_ROOT

from . import VERSION
from .measure import measure
from .release import FrozenInputs, Release, assemble, verify
from .training.bundle import pack_train, unpack_train
from .web_windows import WebArchive, build_web_windows

_INPUT_ROOT = "data/event_vlm"
_DATASET = f"{_INPUT_ROOT}/{VERSION}"

# The configuration catalog reads these declarations directly from source.
PATH_BOUNDARY = NonHydraPathBoundary(
    name="event_vlm.sft",
    fields=(
        BoundaryPathField(
            "dataset",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            required=False,
            must_exist=True,
            allow_role_root=True,
        ),
        BoundaryPathField(
            "campaign",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            required=False,
            must_exist=True,
            allow_role_root=True,
        ),
        BoundaryPathField(
            "prepared",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            required=False,
            must_exist=True,
            allow_role_root=True,
        ),
        BoundaryPathField(
            "evidence_cache",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            required=False,
            must_exist=True,
            allow_role_root=True,
        ),
        BoundaryPathField(
            "web_windows",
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
            "meiji_raw",
            PathRole.EXTERNAL_ASSET,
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
            "archive",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.FILE,
            required=False,
            must_exist=True,
            allow_role_root=True,
        ),
        BoundaryPathField(
            "training_config",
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
            "prepared_inputs",
            PathRole.ARTIFACT,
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
        ),
        BoundaryPathField(
            "token_output",
            PathRole.OUTPUT,
            PathDirection.OUTPUT,
            PathKind.FILE,
            required=False,
        ),
    ),
)


def _project_path(value: str) -> Path:
    root: Path = PROJECT_ROOT
    return (root / Path(value).expanduser()).resolve()


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    windows = commands.add_parser("web-windows", help="cut the frozen Web JPEG clips")
    for name in ("dataset", "campaign", "prepared", "evidence-cache", "output"):
        windows.add_argument(f"--{name}", required=True, type=_project_path)
    windows.add_argument("--workers", type=int, default=1)
    windows.add_argument("--clip-id")

    build = commands.add_parser("assemble", help="publish the integrated dataset")
    check = commands.add_parser(
        "verify", help="check source membership and media hashes"
    )
    probe = commands.add_parser(
        "measure", help="count tokens with the pinned processors"
    )
    for command in (build, check, probe):
        command.add_argument("--inputs", default=_INPUT_ROOT, type=_project_path)
    for command in (build, check):
        command.add_argument("--campaign", required=True, type=_project_path)

    build.add_argument("--web-windows", required=True, type=_project_path)
    build.add_argument("--web-windows-sha256", required=True)
    build.add_argument("--meiji-raw", required=True, type=_project_path)
    build.add_argument("--output", type=_project_path, default=_DATASET)

    check.add_argument("--dataset", type=_project_path, default=_DATASET)
    check.add_argument("--sha256", required=True)

    probe.add_argument("--dataset", required=True, type=_project_path)
    probe.add_argument("--sha256", required=True)
    probe.add_argument("--cache", required=True, type=_project_path)
    probe.add_argument(
        "--output", dest="token_output", required=True, type=_project_path
    )

    pack = commands.add_parser("pack-train", help="bundle the pinned train partition")
    unpack = commands.add_parser(
        "unpack-train", help="verify and unpack a train bundle"
    )
    prepare = commands.add_parser(
        "prepare-train", help="save the fixed M4 training tensors"
    )
    prepare_text = commands.add_parser(
        "prepare-train-text", help="render A1 tool calls from the cached video grids"
    )
    trainer = commands.add_parser("train-m4", help="fine-tune the M4 A1 adapter")
    for command in (pack, prepare, prepare_text, trainer):
        command.add_argument("--inputs", required=True, type=_project_path)
    for command in (pack, unpack, prepare, prepare_text, trainer):
        command.add_argument("--output", required=True, type=_project_path)
    for command in (unpack, prepare, prepare_text, trainer):
        command.add_argument("--manifest-sha256", required=True)
    for command in (prepare, prepare_text, trainer):
        command.add_argument("--cache", required=True, type=_project_path)
    for command in (prepare, trainer):
        command.add_argument(
            "--prepared-inputs", required=command is trainer, type=_project_path
        )
        command.add_argument("--prepared-sha256", required=command is trainer)
    unpack.add_argument("--archive", required=True, type=_project_path)
    unpack.add_argument("--archive-sha256", required=True)
    prepare.add_argument("--workers", type=int, default=4)
    for command in (prepare, prepare_text):
        command.add_argument("--max-length", type=int, default=8192)
    prepare_text.add_argument("--vision-sha256", required=True)
    trainer.add_argument(
        "--config", dest="training_config", required=True, type=_project_path
    )
    trainer.add_argument(
        "--answer-format", choices=("json", "tool_call"), default="tool_call"
    )
    trainer.add_argument("--commit", required=True)
    trainer.add_argument("--precision", choices=("bf16", "nf4"), default="bf16")
    trainer.add_argument("--resume", type=_project_path)
    trainer.add_argument(
        "--drive-output", help="Write checkpoints and logs to this rclone URI"
    )
    trainer.add_argument("--segment-seconds", type=int, default=36000)
    trainer.add_argument("--smoke-examples", type=int)
    trainer.add_argument("--checkpoint-at-step", type=int)
    trainer.add_argument("--stop-after-step", type=int)
    trainer.add_argument("--micro-batch", type=int, default=1)
    trainer.add_argument(
        "--checkpointing", choices=("full", "alternate", "none"), default="full"
    )
    trainer.add_argument(
        "--attention",
        choices=("sdpa", "flash_attention_2"),
        default="flash_attention_2",
    )
    trainer.add_argument("--reference-kernels", action="store_true")
    trainer.add_argument("--data-workers", type=int, default=2)
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = _parser()
    args = parser.parse_args(argv)
    values = {
        name: value for name, value in vars(args).items() if isinstance(value, Path)
    }
    output = next(
        (values[name] for name in ("output", "token_output") if name in values), None
    )
    input_root = values.get("inputs")
    cache_root = values.get("cache")
    raw_root = values.get("meiji_raw")
    try:
        roots = RuntimePathRoots(
            project_root=PROJECT_ROOT,
            data_root=input_root if input_root is not None else PROJECT_ROOT,
            checkpoint_root=values.get("resume", PROJECT_ROOT),
            artifact_root=PROJECT_ROOT,
            output_root=output.parent if output is not None else PROJECT_ROOT,
            cache_root=cache_root if cache_root is not None else PROJECT_ROOT,
            external_asset_root=raw_root if raw_root is not None else PROJECT_ROOT,
        )
        paths = PATH_BOUNDARY.validate(
            values, resolver=PathResolver(roots), independent_artifact_inputs=True
        )
    except PathContractError as exc:
        parser.error(str(exc))

    if args.command == "web-windows":
        archive = WebArchive.load(
            paths.declared("dataset").path,
            paths.declared("campaign").path,
            paths.declared("prepared").path,
            paths.declared("evidence_cache").path,
        )
        build_web_windows(
            archive,
            paths.declared("output").path,
            workers=args.workers,
            clip_id=args.clip_id,
        )
        return

    if args.command == "unpack-train":
        unpack_train(
            paths.declared("archive").path,
            paths.declared("output").path,
            args.archive_sha256,
            args.manifest_sha256,
        )
        return

    inputs = paths.declared("inputs").path
    if args.command == "pack-train":
        print(
            json.dumps(
                pack_train(inputs, paths.declared("output").path), sort_keys=True
            )
        )
    elif args.command == "prepare-train":
        from .training.prepared import prepare_inputs

        if ("prepared_inputs" in paths) != (args.prepared_sha256 is not None):
            parser.error(
                "Pass --prepared-inputs and --prepared-sha256 together to split a combined cache"
            )
        reuse = (
            (paths.declared("prepared_inputs").path, args.prepared_sha256)
            if "prepared_inputs" in paths
            else None
        )
        receipt = prepare_inputs(
            inputs,
            args.manifest_sha256,
            paths.declared("cache").path,
            paths.declared("output").path,
            max_length=args.max_length,
            workers=args.workers,
            reuse_combined=reuse,
        )
        print(json.dumps(receipt, sort_keys=True))
    elif args.command == "prepare-train-text":
        from .training.prepared import prepare_text_inputs
        from .training.text import render_tool_chat

        receipt = prepare_text_inputs(
            inputs,
            args.manifest_sha256,
            paths.declared("cache").path,
            paths.declared("output").path,
            args.vision_sha256,
            max_length=args.max_length,
            answer_format="tool_call",
            render=render_tool_chat,
        )
        print(json.dumps(receipt, sort_keys=True))
    elif args.command == "train-m4":
        from .training.config import TrainingConfig
        from .training.runner import train_m4

        config = paths.declared("training_config").path
        train_m4(
            cfg=TrainingConfig.model_validate_json(config.read_bytes()),
            data_root=inputs,
            prepared_root=paths.declared("prepared_inputs").path,
            prepared_sha256=args.prepared_sha256,
            answer_format=args.answer_format,
            cache=paths.declared("cache").path,
            output=paths.declared("output").path,
            manifest_sha256=args.manifest_sha256,
            commit=args.commit,
            precision=args.precision,
            resume=paths.declared("resume").path if "resume" in paths else None,
            drive_output=args.drive_output,
            segment_seconds=args.segment_seconds,
            smoke_examples=args.smoke_examples,
            checkpoint_at_step=args.checkpoint_at_step,
            stop_after_step=args.stop_after_step,
            micro_batch=args.micro_batch,
            checkpointing=args.checkpointing,
            attention=args.attention,
            reference_kernels=args.reference_kernels,
            data_workers=args.data_workers,
        )
    elif args.command == "assemble":
        sources = FrozenInputs.load(inputs, paths.declared("campaign").path)
        assemble(
            sources,
            paths.declared("web_windows").path,
            args.web_windows_sha256,
            paths.declared("meiji_raw").path,
            paths.declared("output").path,
        )
    elif args.command == "verify":
        sources = FrozenInputs.load(inputs, paths.declared("campaign").path)
        release = Release.load(paths.declared("dataset").path, inputs, args.sha256)
        print(json.dumps(verify(sources, release, args.sha256), sort_keys=True))
    else:
        destination = paths.declared("token_output").path
        if destination.exists():
            raise FileExistsError(destination)
        release = Release.load(paths.declared("dataset").path, inputs, args.sha256)
        write_json_atomic(destination, measure(release, paths.declared("cache").path))


if __name__ == "__main__":
    main()
