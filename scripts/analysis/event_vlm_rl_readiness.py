"""Grade saved Event VLM completions or reanalyze the #4018 artifacts on CPU."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

from src.tasks.ball_refiner_3d.post_training.dataset import sha256_file
from src.tasks.event_vlm.rl_readiness.evaluate import evaluate_run
from src.tasks.event_vlm.rl_readiness.grading import Question
from src.tasks.event_vlm.rl_readiness.reanalyze_4018 import reanalyze_4018
from src.tasks.event_vlm.rl_readiness.records import iter_jsonl
from src.utils.io import write_json_atomic, write_jsonl


def _score(args: argparse.Namespace) -> None:
    questions = list(iter_jsonl(args.questions, Question))
    result = evaluate_run(
        args.run_dir,
        questions,
        manifest_sha256=args.manifest_sha256,
        entropy_dir=args.entropy_dir,
    )
    args.output_dir.mkdir(parents=True, exist_ok=False)
    scored = write_jsonl(
        args.output_dir / "scored_completions.jsonl",
        (asdict(row) for row in result.scored),
    )
    result.summary["scored_completions_sha256"] = sha256_file(scored)
    result.summary["scoring_questions_sha256"] = sha256_file(args.questions)
    write_json_atomic(args.output_dir / "summary.json", result.summary)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    scoring = commands.add_parser("score", help="score a complete generation run")
    scoring.add_argument("--run-dir", type=Path, required=True)
    scoring.add_argument(
        "--questions",
        type=Path,
        required=True,
        help="Labeled Question JSONL from the selected generation manifest",
    )
    scoring.add_argument(
        "--manifest-sha256",
        required=True,
        help="Digest of the verified generation manifest",
    )
    scoring.add_argument("--entropy-dir", type=Path)
    scoring.add_argument("--output-dir", type=Path, required=True)

    reanalysis = commands.add_parser(
        "reanalyze-4018", help="recompute the #4018 metrics"
    )
    reanalysis.add_argument(
        "--source-root",
        type=Path,
        required=True,
        help="Local copy of the relevant files under eval-3585",
    )
    reanalysis.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "score":
        _score(args)
    else:
        write_json_atomic(args.output, reanalyze_4018(args.source_root))


if __name__ == "__main__":
    main()
