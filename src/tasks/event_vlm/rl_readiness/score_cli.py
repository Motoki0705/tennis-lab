"""Grade a saved RL readiness run from a verified labeled question roster."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

from src.tasks.ball_refiner_3d.post_training.dataset import sha256_file
from src.utils.io import write_json_atomic, write_jsonl

from .evaluate import evaluate_run
from .grading import Question
from .records import iter_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument(
        "--questions",
        type=Path,
        required=True,
        help="Labeled Question JSONL from the selected generation manifest",
    )
    parser.add_argument(
        "--manifest-sha256",
        required=True,
        help="Digest of the verified generation manifest",
    )
    parser.add_argument("--entropy-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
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


if __name__ == "__main__":
    main()
