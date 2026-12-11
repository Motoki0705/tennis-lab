"""Evaluate the event VLM validation partition or rescore saved predictions."""

from __future__ import annotations

import argparse
import hashlib
import json
from fcntl import LOCK_EX, LOCK_NB, flock
from fractions import Fraction
from pathlib import Path
from time import perf_counter
from typing import get_args

from src.tasks.ball_refiner_3d.post_training.dataset import sha256_file
from src.tasks.event_vlm.sft.release import Release
from src.tasks.event_vlm.vlm_inputs import EVALUATION_MODEL_SPECS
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

from .format_comparison import compare_formats
from .inference import (
    THINKING_MODELS,
    VLLM_MODELS,
    Backend,
    TransformersBackend,
    VllmBackend,
    generation_settings,
)
from .model_files import model_files_sha256
from .resume import generation_runtime_identity, validate_resume_runtime
from .runner import (
    EvaluationInputs,
    GpuMemory,
    evaluate,
    read_completed_predictions,
    validation_rows,
)
from .scoring import AnswerFormat, Engine, GenerationSettings, compare, read_raw, score
from .tool_generation import THINKING_TOOL_PREFIXES
from .val_bundle import pack_val, unpack_val

PATH_BOUNDARY = NonHydraPathBoundary(
    name="event_vlm.evaluation",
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
            "inputs",
            PathRole.DATA,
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
            "checkpoint",
            PathRole.CHECKPOINT,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            required=False,
            must_exist=True,
            allow_role_root=True,
        ),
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
            "raw",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.FILE,
            required=False,
            must_exist=True,
            allow_role_root=True,
        ),
        BoundaryPathField(
            "reference",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.FILE,
            required=False,
            must_exist=True,
            allow_role_root=True,
        ),
        BoundaryPathField(
            "optimized",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.FILE,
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
            "generation_dir",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            required=False,
            must_exist=True,
            allow_role_root=True,
        ),
        BoundaryPathField(
            "entropy_manifest",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.FILE,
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
            "output",
            PathRole.OUTPUT,
            PathDirection.OUTPUT,
            PathKind.FILE,
            required=False,
        ),
        BoundaryPathField(
            "output_dir",
            PathRole.OUTPUT,
            PathDirection.OUTPUT,
            PathKind.DIRECTORY,
            required=False,
        ),
    ),
)


def _project_path(value: str) -> Path:
    root: Path = PROJECT_ROOT
    return (root / Path(value).expanduser()).resolve()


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
    start = perf_counter()
    engine: Engine = args.engine or (
        "vllm" if args.model in VLLM_MODELS else "transformers"
    )
    if args.model == "M5" and (engine != "vllm" or args.checkpoint is not None):
        raise ValueError(
            "M5 requires its pinned base snapshot and the Qwen4 vLLM backend"
        )
    if args.answer_format == "tool_call" and (engine == "transformers") != (
        args.model == "M1"
    ):
        raise ValueError(
            "Contact tool evaluation uses Transformers for M1 and vLLM for M2–M5"
        )
    default_batch = 1
    default_batched_tokens = None
    if engine == "vllm":
        default_batch = {"M2": 8, "M3": 8, "M4": 4}.get(args.model, 1)
        if args.model == "M4" and args.enable_thinking:
            default_batch, default_batched_tokens = 32, 8192
        elif args.model == "M2" and args.enable_thinking:
            default_batched_tokens = 8192
        elif args.model == "M4" and args.answer_format == "tool_call":
            default_batch, default_batched_tokens = 8, 16384
    batch_size = args.batch_size if args.batch_size is not None else default_batch
    max_num_batched_tokens = (
        args.max_num_batched_tokens
        if args.max_num_batched_tokens is not None
        else default_batched_tokens
    )
    if batch_size < 1:
        raise ValueError("Require a positive batch size")
    if max_num_batched_tokens is not None and (
        engine != "vllm" or max_num_batched_tokens < 1
    ):
        raise ValueError("The batched token budget requires vLLM and a positive value")
    if args.mtp_tokens is not None and (
        engine != "vllm"
        or args.model not in ("M4", "M5")
        or args.checkpoint is not None
        or args.mtp_tokens < 1
    ):
        raise ValueError(
            "MTP requires a pinned M4 or M5 base model, vLLM and a positive token count"
        )
    settings = _input_settings(args)
    generation = generation_settings(
        args.model,
        args.cache,
        max_new_tokens=args.max_new_tokens,
        max_length=args.max_length,
        enable_thinking=args.enable_thinking,
        seed=args.seed,
        answer_format=args.answer_format,
    )
    release = Release.load(
        args.dataset, args.inputs or args.dataset.parent, args.sha256
    )
    rows = validation_rows(release, args.split, args.limit)
    model_identity = model_files_sha256(args.cache, args.model, args.checkpoint)
    output: Path = args.output_dir
    if not args.resume:
        output.mkdir(parents=True, exist_ok=False)
    spec = EVALUATION_MODEL_SPECS[args.model]
    ordered_ids = [row.candidate.candidate_id for row in rows]
    ordered_ids_digest = hashlib.sha256(json.dumps(ordered_ids).encode()).hexdigest()
    run_request = {
        "dataset_sha256": args.sha256,
        "candidate_order_sha256": ordered_ids_digest,
        "count": len(rows),
        "model": spec.repo_id,
        "revision": spec.revision,
        "model_files_sha256": model_identity,
        "checkpoint": args.checkpoint.name if args.checkpoint is not None else None,
        "engine": engine,
        "inputs": settings.model_dump(mode="json"),
        "generation": generation.model_dump(mode="json"),
        "batch_size": batch_size,
        "max_num_batched_tokens": max_num_batched_tokens,
        "mtp_tokens": args.mtp_tokens,
    }
    if generation.enable_thinking and generation.answer_format == "tool_call":
        run_request["tool_call_answer_prefix"] = THINKING_TOOL_PREFIXES[args.model]
    request_path = output / "run_request.json"
    record_path = output / "run.json"
    with (output / "raw.jsonl").open("a+b") as handle:
        flock(handle, LOCK_EX | LOCK_NB)
        saved_identity = None
        saved_run = None
        if args.resume:
            saved_request = json.loads(request_path.read_bytes())
            if (
                not isinstance(saved_request, dict)
                or saved_request.get("model_files_sha256") != model_identity
            ):
                raise ValueError("The saved model file identity is missing or differs")
            saved_request["generation"] = GenerationSettings.model_validate(
                saved_request["generation"]
            ).model_dump(mode="json")
            if "runtime_identity" in saved_request:
                saved_identity = saved_request.pop("runtime_identity")
                if not isinstance(saved_identity, dict):
                    raise ValueError(
                        "The saved request has an invalid runtime identity"
                    )
            if saved_request != run_request:
                raise ValueError(
                    "The saved evaluation settings differ from this request"
                )
            if record_path.exists():
                saved_run = json.loads(record_path.read_bytes())
                if not isinstance(saved_run, dict):
                    raise ValueError("The saved evaluation run must be a JSON object")
        else:
            write_json_atomic(request_path, run_request)
        saved, complete_end = read_completed_predictions(handle)
        resumed = len(saved)
        saved_tokens = sum(row.generated_tokens for row in saved)
        if resumed < len(rows):
            with GpuMemory() as memory:
                load_start = perf_counter()
                backend: Backend
                if engine == "transformers":
                    backend = TransformersBackend(
                        args.model,
                        args.cache,
                        args.checkpoint,
                        generation,
                        batch_size=batch_size,
                    )
                else:
                    backend = VllmBackend(
                        args.model,
                        args.cache,
                        args.checkpoint,
                        generation,
                        concurrency=batch_size,
                        views=max(
                            len(settings.for_sport(row.sport).camera_ids)
                            for row in rows
                        ),
                        max_num_batched_tokens=max_num_batched_tokens,
                        mtp_tokens=args.mtp_tokens,
                    )
                model_load_seconds = perf_counter() - load_start
                runtime = backend.runtime
                runtime_identity = generation_runtime_identity(
                    runtime, generation, batch_size, ordered_ids
                )
                if args.resume:
                    validate_resume_runtime(
                        saved_identity,
                        saved_run,
                        runtime_identity,
                        model=args.model,
                        has_predictions=bool(saved),
                    )
                run_request["runtime_identity"] = runtime_identity
                run = {
                    **run_request,
                    "schema_version": "event_vlm.eval_run.v1",
                    "split": args.split,
                    "model_load_seconds": model_load_seconds,
                    "runtime": runtime,
                    "wall_seconds": None,
                    "count": resumed,
                }

                def start_generation() -> None:
                    if saved_identity is None:
                        write_json_atomic(request_path, run_request)
                    write_json_atomic(record_path, run)
                    handle.truncate(complete_end)

                raw = evaluate(
                    release,
                    rows,
                    backend,
                    handle,
                    dataset_sha256=args.sha256,
                    model=args.model,
                    model_files_sha256=model_identity,
                    engine=engine,
                    checkpoint=args.checkpoint,
                    inputs=settings,
                    generation=generation,
                    saved=saved,
                    peak_memory=memory.observed_peak,
                    before_generation=start_generation,
                )
            wall_seconds = perf_counter() - start
            peak, peak_unavailable = memory.observed_peak()
            missing_vram = {
                row.peak_vram_unavailable_reason
                for row in raw
                if row.peak_vram_unavailable_reason is not None
            }
            if peak_unavailable is not None:
                missing_vram.add(peak_unavailable)
            peaks = (peak, *(row.peak_vram_mib for row in raw))
            run.update(
                wall_seconds=wall_seconds,
                samples_per_wall_second=(len(raw) - resumed) / wall_seconds,
                generated_tokens_per_wall_second=(
                    sum(row.generated_tokens for row in raw) - saved_tokens
                )
                / wall_seconds,
                resumed_predictions=resumed,
                gpu_memory_sample_timeouts=memory.sample_timeouts,
                peak_vram_mib=None
                if missing_vram
                else max((value for value in peaks if value is not None), default=None),
                peak_vram_unavailable_reasons=sorted(missing_vram),
            )
        else:
            if saved_run is None:
                raise ValueError("The completed evaluation is missing run.json")
            recorded_identity = saved_identity or saved_run.get("runtime_identity")
            if recorded_identity is not None:
                validate_resume_runtime(
                    saved_identity,
                    saved_run,
                    recorded_identity,
                    model=args.model,
                    has_predictions=bool(saved),
                )
            raw = evaluate(
                release,
                rows,
                None,
                handle,
                dataset_sha256=args.sha256,
                model=args.model,
                model_files_sha256=model_identity,
                engine=engine,
                checkpoint=args.checkpoint,
                inputs=settings,
                generation=generation,
                saved=saved,
                peak_memory=lambda: (None, None),
            )
            handle.truncate(complete_end)
            run = saved_run
        run["count"] = len(raw)
        write_json_atomic(output / "metrics.json", score(raw))
        write_json_atomic(record_path, run)
        names = ("raw.jsonl", "metrics.json", "run.json", request_path.name)
        (output / "SHA256SUMS").write_text(
            "".join(f"{sha256_file(output / name)}  {name}\n" for name in names),
            encoding="utf-8",
        )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    entropy = commands.add_parser(
        "token-entropy", help="measure M2 entropy on saved val completions"
    )
    entropy.add_argument("--generation-dir", type=_project_path, required=True)
    entropy.add_argument(
        "--manifest", dest="entropy_manifest", type=_project_path, required=True
    )
    entropy.add_argument("--dataset", type=_project_path, required=True)
    entropy.add_argument("--inputs", type=_project_path, required=True)
    entropy.add_argument("--db-qa-jsonl", type=_project_path, required=True)
    entropy.add_argument("--db-qa-bundle", type=_project_path, required=True)
    entropy.add_argument("--cache", type=_project_path, required=True)
    entropy.add_argument("--checkpoint", type=_project_path)
    entropy.add_argument(
        "--output", dest="output_dir", type=_project_path, required=True
    )
    entropy.add_argument("--position-chunk-size", type=int, default=32)
    entropy.add_argument("--vocab-chunk-size", type=int, default=32768)
    entropy.add_argument(
        "--verify-direct",
        action="store_true",
        help="also project each completion without chunking",
    )
    entropy.add_argument("--resume", action="store_true")
    run = commands.add_parser("run")
    run.add_argument("--split", default="val", choices=("val",))
    run.add_argument("--dataset", type=_project_path, required=True)
    run.add_argument("--inputs", type=_project_path)
    run.add_argument("--sha256", required=True)
    run.add_argument("--model", choices=tuple(EVALUATION_MODEL_SPECS), required=True)
    run.add_argument("--cache", type=_project_path, required=True)
    run.add_argument("--checkpoint", type=_project_path)
    run.add_argument("--engine", choices=get_args(Engine))
    run.add_argument("--config", type=_project_path)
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
    run.add_argument("--batch-size", type=int)
    run.add_argument("--max-num-batched-tokens", type=int)
    run.add_argument("--mtp-tokens", type=int)
    run.add_argument("--answer-format", choices=get_args(AnswerFormat), default="free")
    run.add_argument("--resume", action="store_true")
    run.add_argument("--max-length", type=int)
    run.add_argument("--max-new-tokens", type=int)
    run.add_argument(
        "--enable-thinking",
        action="store_true",
        help="use thinking mode with M2, M4 or M5",
    )
    run.add_argument("--seed", type=int)
    run.add_argument("--limit", type=int)
    run.add_argument("--output", dest="output_dir", type=_project_path, required=True)
    rescore = commands.add_parser("rescore")
    rescore.add_argument("--raw", type=_project_path, required=True)
    rescore.add_argument("--output", type=_project_path, required=True)
    parity = commands.add_parser("compare")
    parity.add_argument("--reference", type=_project_path, required=True)
    parity.add_argument("--optimized", type=_project_path, required=True)
    parity.add_argument("--output", type=_project_path, required=True)
    parity.add_argument(
        "--answer-formats",
        action="store_true",
        help="compare a free reference with a clarified or tool-call run",
    )
    pack = commands.add_parser("pack-val")
    pack.add_argument("--data-root", dest="inputs", type=_project_path, required=True)
    pack.add_argument("--release-sha256", required=True)
    pack.add_argument("--archive", dest="output", type=_project_path, required=True)
    unpack = commands.add_parser("unpack-val")
    unpack.add_argument("--archive", type=_project_path, required=True)
    unpack.add_argument(
        "--destination", dest="output_dir", type=_project_path, required=True
    )
    unpack.add_argument("--archive-sha256", required=True)
    unpack.add_argument("--manifest-sha256", required=True)
    pak = commands.add_parser("pass-at-k")
    pak.add_argument("--dataset", type=_project_path, required=True)
    pak.add_argument("--inputs", type=_project_path, required=True)
    pak.add_argument("--sha256", required=True)
    pak.add_argument("--cache", type=_project_path, required=True)
    pak.add_argument("--model", choices=sorted(EVALUATION_MODEL_SPECS), default="M2")
    pak.add_argument("--engine", choices=("vllm", "transformers"), default="vllm")
    pak.add_argument("--checkpoint", type=_project_path, default=None)
    pak.add_argument(
        "--expected-model-files-sha256",
        help="Pin the file set of a vLLM merged checkpoint without base model metadata.",
    )
    pak.add_argument(
        "--adapter-spec",
        action="append",
        default=[],
        help="name=path pair for transformers LoRA pass@k (repeatable)",
    )
    pak.add_argument("--limit", type=int, default=None)
    pak.add_argument("--n-samples", type=int, default=16)
    pak.add_argument("--temperature", type=float, default=0.7)
    pak.add_argument("--top-p", type=float, default=0.8)
    pak.add_argument("--top-k", type=int, default=20)
    pak.add_argument("--seed", type=int, default=0)
    pak.add_argument("--batch-size", type=int, default=16)
    pak.add_argument("--max-length", type=int, default=8192)
    pak.add_argument("--max-new-tokens", type=int, default=128)
    pak.add_argument("--max-num-batched-tokens", type=int, default=32768)
    pak.add_argument(
        "--enable-thinking",
        action="store_true",
        help="enable thinking mode (<think>...</think>) during vLLM evaluation",
    )
    pak.add_argument("--output", dest="output_dir", type=_project_path, required=True)
    args = parser.parse_args(argv)
    if args.command == "run":
        if args.enable_thinking and args.model not in THINKING_MODELS:
            parser.error(
                "Only M2, M4 and M5 support --enable-thinking in this evaluation"
            )
        if args.enable_thinking and args.engine == "transformers":
            parser.error("--enable-thinking requires vLLM for candidate-specific seeds")
        if args.seed is not None and not args.enable_thinking:
            parser.error("--seed requires --enable-thinking")
    if (
        args.command == "pass-at-k"
        and args.engine == "transformers"
        and args.enable_thinking
    ):
        raise ValueError(
            "--enable-thinking is not supported with --engine transformers; use --engine vllm"
        )
    values = {
        name: value for name, value in vars(args).items() if isinstance(value, Path)
    }
    output = values.get("output") or values["output_dir"]
    roots = RuntimePathRoots(
        project_root=PROJECT_ROOT,
        data_root=values.get("inputs", PROJECT_ROOT),
        checkpoint_root=values.get("checkpoint", PROJECT_ROOT),
        artifact_root=PROJECT_ROOT,
        output_root=output.parent,
        cache_root=values.get("cache", PROJECT_ROOT),
        external_asset_root=PROJECT_ROOT,
    )
    try:
        paths = PATH_BOUNDARY.validate(
            values, resolver=PathResolver(roots), independent_artifact_inputs=True
        )
    except PathContractError as exc:
        parser.error(str(exc))
    vars(args).update({name: paths.declared(name).path for name in paths})

    if args.command == "token-entropy":
        from ..rl_readiness.entropy_run import evaluate_saved_entropy

        stats = evaluate_saved_entropy(
            generation_dir=args.generation_dir,
            manifest_path=args.entropy_manifest,
            dataset=args.dataset,
            inputs_root=args.inputs,
            db_qa_jsonl=args.db_qa_jsonl,
            db_qa_bundle=args.db_qa_bundle,
            cache=args.cache,
            checkpoint=args.checkpoint,
            output=args.output_dir,
            position_chunk_size=args.position_chunk_size,
            vocab_chunk_size=args.vocab_chunk_size,
            verify_direct=args.verify_direct,
            resume=args.resume,
        )
        print(json.dumps(stats, ensure_ascii=False))
    elif args.command == "run":
        _run(args)
    elif args.command == "rescore":
        if args.raw == args.output:
            parser.error("The rescore output must differ from the raw input")
        write_json_atomic(args.output, score(read_raw(args.raw)))
    elif args.command == "compare":
        if args.output in {args.reference, args.optimized}:
            parser.error("The comparison output must differ from both raw inputs")
        comparison = compare_formats if args.answer_formats else compare
        write_json_atomic(
            args.output, comparison(read_raw(args.reference), read_raw(args.optimized))
        )
    elif args.command == "pack-val":
        print(
            json.dumps(
                pack_val(args.inputs, args.release_sha256, args.output), sort_keys=True
            )
        )
    elif args.command == "pass-at-k":
        from .pass_at_k import (
            evaluate_pass_at_k_transformers,
            evaluate_pass_at_k_vllm,
        )

        if args.engine == "transformers":
            if (
                args.checkpoint is not None
                or args.expected_model_files_sha256 is not None
            ):
                parser.error(
                    "--checkpoint and --expected-model-files-sha256 require --engine vllm"
                )
            specs: list[tuple[str, Path]] = []
            for raw_spec in args.adapter_spec:
                if "=" not in raw_spec:
                    parser.error(f"--adapter-spec must be name=path, got {raw_spec!r}")
                name, path_str = raw_spec.split("=", 1)
                specs.append((name, _project_path(path_str)))
            if not specs:
                parser.error(
                    "--engine transformers requires at least one --adapter-spec"
                )
            summary = evaluate_pass_at_k_transformers(
                dataset=args.dataset,
                inputs_root=args.inputs,
                dataset_sha256=args.sha256,
                cache=args.cache,
                model_id=args.model,
                adapter_specs=specs,
                output_dir=args.output_dir,
                n_samples=args.n_samples,
                temperature=args.temperature,
                top_p=args.top_p,
                top_k=args.top_k,
                seed=args.seed,
                max_length=args.max_length,
                max_new_tokens=args.max_new_tokens,
                limit=args.limit,
            )
        else:
            if args.adapter_spec:
                parser.error("--adapter-spec requires --engine transformers")
            summary = evaluate_pass_at_k_vllm(
                dataset=args.dataset,
                inputs_root=args.inputs,
                dataset_sha256=args.sha256,
                cache=args.cache,
                model=args.model,
                checkpoint=args.checkpoint,
                expected_model_files_sha256=args.expected_model_files_sha256,
                output_dir=args.output_dir,
                n_samples=args.n_samples,
                temperature=args.temperature,
                top_p=args.top_p,
                top_k=args.top_k,
                seed=args.seed,
                batch_size=args.batch_size,
                max_length=args.max_length,
                max_new_tokens=args.max_new_tokens,
                max_num_batched_tokens=args.max_num_batched_tokens,
                enable_thinking=args.enable_thinking,
            )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    else:
        unpack_val(
            args.archive, args.output_dir, args.archive_sha256, args.manifest_sha256
        )


if __name__ == "__main__":
    main()
