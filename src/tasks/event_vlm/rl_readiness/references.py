"""Resolve scoring references through the generation manifest's pinned inputs."""

from __future__ import annotations

from pathlib import Path

from src.tasks.event_vlm.db_qa.eval_vllm import load_val_records
from src.tasks.event_vlm.sft.release import Release
from src.utils.inference_benchmark_inputs import read_pinned_json

from .grading import Question
from .manifest import MANIFEST_VERSION, SUBSETS, quarter_question_ids
from .records import RunRequest, Task, question_ids_sha256


def load_scoring_questions(
    request: RunRequest, *, manifest_path: Path, a1_dataset: Path, db_qa_jsonl: Path
) -> list[Question]:
    """Verify the input chain and return the references for the requested val subset."""
    manifest = read_pinned_json(manifest_path, request.manifest_sha256)
    if (
        manifest.get("schema_version") != MANIFEST_VERSION
        or manifest.get("split") != "val"
        or request.split != "val"
    ):
        raise ValueError(
            "Scoring requires the generation manifest for fixed val inputs"
        )
    subset = (request.model_extra or {}).get("subset")
    if subset not in SUBSETS or request.question_ids_sha256 is None:
        raise ValueError(
            "Scoring requires the generation subset and question IDs digest"
        )

    release = Release.load(a1_dataset, a1_dataset, manifest["a1_manifest_sha256"])
    a1 = release.evaluation("val")
    db_qa = load_val_records(
        db_qa_jsonl, expected_sha256=manifest["db_qa_jsonl_sha256"]
    )
    targets: dict[Task, dict[str, Question]] = {
        "a1": {row.candidate.candidate_id: Question.from_a1(row) for row in a1},
        "db_qa": {row.question_id: Question.from_db_qa(row) for row in db_qa},
    }
    counts = {task: len(questions) for task, questions in targets.items()}
    if counts != manifest["question_counts"] or counts != {
        "a1": len(a1),
        "db_qa": len(db_qa),
    }:
        raise ValueError("Scoring references differ from the manifest question counts")
    if subset == "full":
        selected = {task: sorted(questions) for task, questions in targets.items()}
    elif subset == "quarter":
        selected = quarter_question_ids(manifest, a1, db_qa)
    else:
        selected = manifest[subset]["question_ids"]
    if selected.keys() != targets.keys() or any(
        ids != sorted(set(ids)) or not set(ids) <= targets[task].keys()
        for task, ids in selected.items()
    ):
        raise ValueError("Invalid question selection in the generation manifest")
    questions = [targets[task][qid] for task, ids in selected.items() for qid in ids]
    digest = question_ids_sha256(question.key for question in questions)
    if (
        not questions
        or digest != request.question_ids_sha256
        or (
            subset in ("pilot", "smoke")
            and digest != manifest[subset]["question_ids_sha256"]
        )
    ):
        raise ValueError("Question roster differs from the generation selection")
    return questions
