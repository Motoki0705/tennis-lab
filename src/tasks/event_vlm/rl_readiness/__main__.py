"""Generate, measure and score RL readiness on the fixed Event VLM val split."""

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

from .manifest import MANIFEST_PATH, SUBSETS
from .profile import (
    DEFAULT_QUESTION_BATCH_SIZE,
    DEFAULT_SEED,
    GENERATION_PROFILES,
    MAX_QUESTION_BATCH_SIZE,
)
from .records import GENERATION_PROFILE_V1, GENERATION_PROFILE_V2

PATH_BOUNDARY = NonHydraPathBoundary(
    name="event_vlm.rl_readiness",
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
            "manifest_path",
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
            "entropy_dir",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            required=False,
            must_exist=True,
            allow_role_root=True,
        ),
        BoundaryPathField(
            "source_root",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            required=False,
            must_exist=True,
            allow_role_root=True,
        ),
        BoundaryPathField(
            "generation_python",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.FILE,
            required=False,
            must_exist=True,
            allow_role_root=True,
        ),
        BoundaryPathField(
            "inputs_root",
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
            "output",
            PathRole.OUTPUT,
            PathDirection.OUTPUT,
            PathKind.DIRECTORY,
            required=False,
        ),
        BoundaryPathField(
            "output_file",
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


def _python_path(value: str) -> Path:
    # Keep the executable's symlink so Python sees the virtual environment.
    return Path(value).expanduser().absolute()


def _model_inputs(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--dataset", type=_project_path, required=True)
    parser.add_argument(
        "--inputs", dest="inputs_root", type=_project_path, required=True
    )
    parser.add_argument("--db-qa-jsonl", type=_project_path, required=True)
    parser.add_argument("--db-qa-bundle", type=_project_path, required=True)
    parser.add_argument("--cache", type=_project_path, required=True)
    parser.add_argument("--checkpoint", type=_project_path)
    parser.add_argument("--expected-model-files-sha256")


def _generation_options(
    parser: argparse.ArgumentParser, *, default_subset: str
) -> None:
    parser.add_argument("--split", choices=("val",), default="val")
    parser.add_argument("--subset", choices=SUBSETS, default=default_subset)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--generation-profile",
        choices=tuple(GENERATION_PROFILES),
        default=GENERATION_PROFILE_V1,
    )
    parser.add_argument(
        "--question-batch-size",
        type=int,
        choices=range(1, MAX_QUESTION_BATCH_SIZE + 1),
        default=DEFAULT_QUESTION_BATCH_SIZE,
        help="questions scheduled together by vLLM",
    )


def _entropy_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--position-chunk-size", type=int, default=32)
    parser.add_argument("--vocab-chunk-size", type=int, default=32768)
    parser.add_argument(
        "--verify-direct",
        action="store_true",
        help="also compute unchunked entropy for four fixed completions",
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser(
        "run", help="generate, measure entropy and score in order"
    )
    _model_inputs(run)
    _generation_options(run, default_subset="pilot")
    _entropy_options(run)
    run.add_argument("--generation-python", type=_python_path)
    run.add_argument("--drive-output", help="publish each stage to this rclone URI")
    run.add_argument("--output", type=_project_path, required=True)

    generation = commands.add_parser("generate", help="generate fixed val completions")
    _model_inputs(generation)
    _generation_options(generation, default_subset="full")
    generation.add_argument("--output", type=_project_path, required=True)

    budget = commands.add_parser(
        "check-prompt-budget", help="render prompts and verify the output budget on CPU"
    )
    _model_inputs(budget)
    budget.add_argument(
        "--subset",
        choices=SUBSETS,
        help="readiness prompts only (default: val comparison and readiness pilot)",
    )
    budget.add_argument(
        "--generation-profile",
        choices=tuple(GENERATION_PROFILES),
        default=GENERATION_PROFILE_V2,
    )
    budget.add_argument(
        "--output", dest="output_file", type=_project_path, required=True
    )

    entropy = commands.add_parser(
        "token-entropy", help="measure entropy on saved val completions"
    )
    _model_inputs(entropy)
    _entropy_options(entropy)
    entropy.add_argument("--generation-dir", type=_project_path, required=True)
    entropy.add_argument(
        "--manifest", dest="manifest_path", type=_project_path, default=MANIFEST_PATH
    )
    entropy.add_argument("--output", type=_project_path, required=True)
    entropy.add_argument("--resume", action="store_true")

    score = commands.add_parser("score", help="score a complete generation run")
    score.add_argument(
        "--run-dir", dest="generation_dir", type=_project_path, required=True
    )
    score.add_argument(
        "--manifest", dest="manifest_path", type=_project_path, default=MANIFEST_PATH
    )
    score.add_argument(
        "--a1-dataset", dest="dataset", type=_project_path, required=True
    )
    score.add_argument("--db-qa-jsonl", type=_project_path, required=True)
    score.add_argument("--entropy-dir", type=_project_path)
    score.add_argument("--output-dir", dest="output", type=_project_path, required=True)
    score.add_argument("--resume", action="store_true")

    reanalysis = commands.add_parser(
        "reanalyze-4018", help="recompute the #4018 metrics"
    )
    reanalysis.add_argument("--source-root", type=_project_path, required=True)
    reanalysis.add_argument(
        "--output", dest="output_file", type=_project_path, required=True
    )
    args = vars(parser.parse_args(argv))

    values = {name: value for name, value in args.items() if isinstance(value, Path)}
    try:
        output = values.get("output") or values["output_file"]
        roots = RuntimePathRoots(
            project_root=PROJECT_ROOT,
            data_root=values.get("inputs_root", PROJECT_ROOT),
            artifact_root=PROJECT_ROOT,
            checkpoint_root=values.get("checkpoint", PROJECT_ROOT),
            output_root=output.parent,
            cache_root=values.get("cache", PROJECT_ROOT),
            external_asset_root=PROJECT_ROOT,
        )
        paths = PATH_BOUNDARY.validate(
            values, resolver=PathResolver(roots), independent_artifact_inputs=True
        )
    except PathContractError as error:
        parser.error(str(error))
    for name in paths:
        if name != "generation_python":
            args[name] = paths.declared(name).path

    command = args.pop("command")
    if command == "run":
        import subprocess

        from .pipeline import run_pipeline

        try:
            result = run_pipeline(manifest_path=MANIFEST_PATH, **args)
        except subprocess.CalledProcessError as error:
            parser.exit(
                error.returncode if error.returncode > 0 else 128 - error.returncode
            )
    elif command == "generate":
        from .generation import generate

        result = generate(**args)
    elif command == "check-prompt-budget":
        from .prompt_budget import check_prompt_budget

        result = check_prompt_budget(**args)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        if result["over_budget"]:
            parser.exit(
                2, "Prompt budget exceeded. See the saved prompt budget report.\n"
            )
        return
    elif command == "token-entropy":
        from .entropy_run import evaluate_saved_entropy

        result = evaluate_saved_entropy(**args)
    elif command == "score":
        from .evaluate import save_score

        save_score(**args)
        return
    else:
        from .reanalyze_4018 import reanalyze_4018

        write_json_atomic(args["output_file"], reanalyze_4018(args["source_root"]))
        return
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
