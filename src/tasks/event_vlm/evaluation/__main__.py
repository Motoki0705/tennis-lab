"""Evaluate the event VLM validation partition or rescore saved predictions."""

from __future__ import annotations

import argparse
from fractions import Fraction
from pathlib import Path
from time import perf_counter
from typing import get_args

from src.tasks.ball_refiner_3d.post_training.dataset import sha256_file
from src.tasks.event_vlm.sft.release import Release
from src.tasks.event_vlm.vlm_inputs import MODEL_SPECS
from src.utils.io import write_json_atomic

from .inference import Backend, TransformersBackend, VllmBackend
from .runner import EvaluationInputs, GpuMemory, evaluate, validation_rows
from .scoring import Engine, GenerationSettings, compare, read_raw, score


def _size(value: str) -> tuple[int, int]:
    width, sep, height = value.lower().partition("x")
    if not sep or not width.isdecimal() or not height.isdecimal():
        raise argparse.ArgumentTypeError("Size must be WIDTHxHEIGHT")
    return int(width), int(height)


def _input_settings(args: argparse.Namespace) -> EvaluationInputs:
    base = (
        EvaluationInputs()
        if args.config is None
        else EvaluationInputs.model_validate_json(args.config.read_bytes())
    )
    values = base.model_dump()
    for key in ("before_s", "after_s", "size", "show_upstream_kind"):
        if getattr(args, key) is not None:
            values[key] = getattr(args, key)
    if args.fps is not None:
        fps = Fraction(args.fps)
        values["fps"] = (fps.numerator, fps.denominator)
    for option in args.views:
        sport, sep, views = option.partition("=")
        if not sep:
            values["tennis_views"] = values["soft_tennis_views"] = tuple(
                sport.split(",")
            )
        elif sport in {"tennis", "soft_tennis"}:
            values[f"{sport}_views"] = tuple(views.split(","))
        else:
            raise ValueError(f"Unknown sport in --views: {sport}")
    settings: EvaluationInputs = EvaluationInputs.model_validate(values)
    settings.for_sport("tennis")
    settings.for_sport("soft_tennis")
    return settings


def _run(args: argparse.Namespace) -> None:
    if args.batch_size < 1 or args.max_length <= args.max_new_tokens:
        raise ValueError(
            "Require a positive batch size and room in the context for the prompt"
        )
    settings = _input_settings(args)
    generation = GenerationSettings(
        max_new_tokens=args.max_new_tokens, max_length=args.max_length
    )
    release = Release.load(
        args.dataset, args.inputs or args.dataset.parent, args.sha256
    )
    rows = validation_rows(release, args.split, args.limit)
    args.output.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    backend: Backend
    with GpuMemory() as memory:
        if args.engine == "transformers":
            backend = TransformersBackend(
                args.model, args.cache, args.checkpoint, generation
            )
        else:
            backend = VllmBackend(
                args.model,
                args.cache,
                args.checkpoint,
                generation,
                concurrency=args.batch_size,
                views=max(
                    len(settings.for_sport(row.sport).camera_ids) for row in rows
                ),
            )
        loaded = perf_counter()
        with (args.output / "raw.jsonl").open("x", encoding="utf-8") as handle:
            raw = evaluate(
                release,
                rows,
                backend,
                handle,
                dataset_sha256=args.sha256,
                model=args.model,
                engine=args.engine,
                checkpoint=args.checkpoint,
                inputs=settings,
                generation=generation,
                batch_size=args.batch_size,
                peak_memory=memory.batch_peak,
            )
    write_json_atomic(args.output / "metrics.json", score(raw))
    write_json_atomic(
        args.output / "run.json",
        {
            "schema_version": "event_vlm.eval_run.v1",
            "dataset_sha256": args.sha256,
            "split": args.split,
            "count": len(raw),
            "model": MODEL_SPECS[args.model].repo_id,
            "revision": MODEL_SPECS[args.model].revision,
            "checkpoint": args.checkpoint.name if args.checkpoint is not None else None,
            "engine": args.engine,
            "runtime": backend.runtime,
            "inputs": settings.model_dump(mode="json"),
            "generation": generation.model_dump(mode="json"),
            "batch_size": args.batch_size,
            "model_load_seconds": loaded - start,
            "wall_seconds": perf_counter() - start,
            "peak_vram_mib": memory.peak,
        },
    )
    names = ("raw.jsonl", "metrics.json", "run.json")
    (args.output / "SHA256SUMS").write_text(
        "".join(f"{sha256_file(args.output / name)}  {name}\n" for name in names),
        encoding="utf-8",
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("--split", default="val", choices=("val",))
    run.add_argument("--dataset", type=Path, required=True)
    run.add_argument("--inputs", type=Path)
    run.add_argument("--sha256", required=True)
    run.add_argument("--model", choices=tuple(MODEL_SPECS), required=True)
    run.add_argument("--cache", type=Path, required=True)
    run.add_argument("--checkpoint", type=Path)
    run.add_argument("--engine", default="transformers", choices=get_args(Engine))
    run.add_argument("--config", type=Path)
    run.add_argument("--fps")
    run.add_argument("--before-s", type=float)
    run.add_argument("--after-s", type=float)
    run.add_argument("--size", type=_size)
    run.add_argument(
        "--views", action="append", default=[], metavar="[SPORT=]CAM0,CAM3"
    )
    run.add_argument(
        "--show-upstream-kind", action=argparse.BooleanOptionalAction, default=None
    )
    run.add_argument("--batch-size", type=int, default=1)
    run.add_argument("--max-length", type=int, default=8192)
    run.add_argument("--max-new-tokens", type=int, default=128)
    run.add_argument("--limit", type=int)
    run.add_argument("--output", type=Path, required=True)
    rescore = commands.add_parser("rescore")
    rescore.add_argument("--raw", type=Path, required=True)
    rescore.add_argument("--output", type=Path, required=True)
    parity = commands.add_parser("compare")
    parity.add_argument("--reference", type=Path, required=True)
    parity.add_argument("--optimized", type=Path, required=True)
    parity.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "run":
        _run(args)
    elif args.command == "rescore":
        if args.raw.resolve() == args.output.resolve():
            parser.error("The rescore output must differ from the raw input")
        write_json_atomic(args.output, score(read_raw(args.raw)))
    else:
        if args.output.resolve() in {
            args.reference.resolve(),
            args.optimized.resolve(),
        }:
            parser.error("The comparison output must differ from both raw inputs")
        write_json_atomic(
            args.output, compare(read_raw(args.reference), read_raw(args.optimized))
        )


if __name__ == "__main__":
    main()
