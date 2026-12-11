import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from scripts.analysis.event_vlm_rl_readiness import main
from src.tasks.event_vlm.db_qa.schema import AnswerSpec
from src.tasks.event_vlm.rl_readiness.aggregation import (
    Bootstrap,
    summarize,
    summarize_question,
)
from src.tasks.event_vlm.rl_readiness.evaluate import evaluate_run
from src.tasks.event_vlm.rl_readiness.grading import Question, grade_text
from src.tasks.event_vlm.rl_readiness.reanalyze_4018 import verify_steps
from src.tasks.event_vlm.rl_readiness.records import (
    GENERATION_PROFILE_V1,
    CompletionRecord,
    question_ids_sha256,
    token_ids_sha256,
)
from src.tasks.event_vlm.schema import ContactLabel
from src.utils.io import write_jsonl

SHA = "a" * 64
THOUGHT = "I inspected the whole point.</think>\n"


def _xml(
    kind: str = "shot",
    subtype: str = "groundstroke_forehand",
    *,
    status: str = "resolved",
) -> str:
    return (
        f"{THOUGHT}<tool_call>\n<function=submit_contact>\n"
        f"<parameter=status>\n{status}\n</parameter>\n"
        f"<parameter=kind>\n{kind}\n</parameter>\n"
        f"<parameter=subtype>\n{subtype}\n</parameter>\n</function>\n</tool_call>"
    )


def _a1(id_: str, clip: str, *, status: str = "resolved") -> Question:
    label = (
        ContactLabel(status="resolved", kind="shot", subtype="groundstroke_forehand")
        if status == "resolved"
        else ContactLabel(status="unresolved")
    )
    return Question(
        question_id=id_,
        task="a1",
        split="val",
        source="oracle_gt",
        cluster_id=clip,
        contact_label=label,
    )


def _db(spec: AnswerSpec) -> Question:
    return Question(
        question_id="same",
        task="db_qa",
        split="val",
        source="db_qa",
        cluster_id="point-1",
        question_type="contact_classification"
        if spec.answer_type == "contact_a1"
        else "interval_shot_count",
        db_qa_answer=spec,
    )


def _run_data(root: Path) -> tuple[list[Question], list[dict[str, Any]]]:
    questions = [
        _a1("same", "clip-1"),
        _a1("unresolved", "clip-1", status="unresolved"),
        _db(AnswerSpec(answer_type="integer", value=4, answer_bucket="4")),
    ]
    (root / "run_request.json").write_text(
        json.dumps(
            {
                "generation_profile_version": GENERATION_PROFILE_V1,
                "manifest_sha256": SHA,
                "model_files_sha256": SHA,
                "seed": 0,
                "split": "val",
                "samples_per_question": 8,
                "question_ids_sha256": question_ids_sha256(q.key for q in questions),
            }
        ),
        encoding="utf-8",
    )
    texts = [
        [
            _xml(),
            _xml(subtype="groundstroke_backhand"),
            _xml(subtype="made_up"),
            _xml(),
            "unfinished",
            f"{THOUGHT}broken XML",
            _xml(),
            _xml(),
        ],
        [_xml("null", "null", status="unresolved")] * 8,
        [f'{THOUGHT}{{"answer":4}}'] * 8,
    ]
    rows = []
    for question, samples in zip(questions, texts, strict=True):
        for i, text in enumerate(samples):
            cut = question is questions[0] and i == 3
            rows.append(
                CompletionRecord(
                    question_id=question.question_id,
                    task=question.task,
                    split="val",
                    sample_index=i,
                    group_index=0,
                    text=text,
                    token_ids=[11] if i == 0 else [3, 5, 11],
                    finish_reason="length" if cut else "stop",
                    truncated=cut,
                    prompt_token_ids_sha256=token_ids_sha256([21, 34]),
                    prompt_token_count=2,
                ).model_dump(mode="json")
            )
    write_jsonl(root / "completions.jsonl", reversed(rows))
    return questions, rows


def _entropy_artifact(root: Path, rows: list[dict[str, Any]]) -> Path:
    entropy = root / "entropy"
    entropy.mkdir()
    cohort_means = ([4.0] + [2.0] * 7) + [6.0] * 8 + [8.0] * 8
    stats = []
    for row, value in zip(rows, cohort_means, strict=True):
        total = {
            "sum_nats": value * len(row["token_ids"]),
            "mean_nats": value,
            "token_count": len(row["token_ids"]),
        }
        stats.append(
            {
                **{
                    key: row[key]
                    for key in ("question_id", "task", "sample_index", "split")
                },
                "total": total,
                "answer": total,
                "reasoning": {"sum_nats": 0.0, "mean_nats": None, "token_count": 0},
            }
        )
    write_jsonl(entropy / "entropy.jsonl", stats)
    (entropy / "entropy_request.json").write_text(
        json.dumps(
            {
                "completions_sha256": hashlib.sha256(
                    (root / "completions.jsonl").read_bytes()
                ).hexdigest(),
                "entropy_version": "synthetic.v1",
            }
        ),
        encoding="utf-8",
    )
    return entropy


def test_score_command_writes_joined_metrics_and_scored_completions(
    tmp_path: Path,
) -> None:
    questions, rows = _run_data(tmp_path)
    entropy = _entropy_artifact(tmp_path, rows)
    roster = write_jsonl(
        tmp_path / "questions.jsonl", [q.model_dump(mode="json") for q in questions]
    )
    output = tmp_path / "scored"
    main(
        [
            "score",
            "--run-dir",
            str(tmp_path),
            "--questions",
            str(roster),
            "--manifest-sha256",
            SHA,
            "--entropy-dir",
            str(entropy),
            "--output-dir",
            str(output),
        ]
    )
    summary = json.loads((output / "summary.json").read_bytes())
    scored_bytes = (output / "scored_completions.jsonl").read_bytes()
    assert len(scored_bytes.splitlines()) == 24
    assert (
        summary["scored_completions_sha256"] == hashlib.sha256(scored_bytes).hexdigest()
    )
    assert (
        summary["scoring_questions_sha256"]
        == hashlib.sha256(roster.read_bytes()).hexdigest()
    )
    assert summary["entropy_request"]["entropy_version"] == "synthetic.v1"
    assert summary["overall"]["scores"]["a1_subtype"]["pass@1"]["value"] == 0.5


def test_saved_run_preserves_grading_denominators_and_joins_entropy(
    tmp_path: Path,
) -> None:
    questions, rows = _run_data(tmp_path)
    entropy = _entropy_artifact(tmp_path, rows)
    result = evaluate_run(tmp_path, questions, manifest_sha256=SHA, entropy_dir=entropy)
    overview = result.summary["overall"]
    scores = overview["scores"]
    assert len(result.scored) == overview["completions"] == 24
    assert scores["a1_kind"]["pass@1"]["value"] == 5 / 8
    assert scores["a1_kind"]["pass@64"]["value"] is None
    assert scores["a1_subtype"]["pass@1"]["value"] == 4 / 8
    assert scores["a1_exact"]["pass@1"]["value"] == 0.75
    assert scores["db_qa"]["pass@1"]["value"] == 1
    assert overview["score_support"]["a1_subtype"] == {
        "questions": 1,
        "completions": 8,
        "valid_answers": 4,
    }
    assert overview["counts"]["a1_exact_disagree_truncated"] == 1
    assert overview["counts"]["a1_kind_disagree"] == 1
    assert overview["reward_groups"] == {
        "all_correct": 2,
        "all_incorrect": 0,
        "constant_partial": 0,
        "nonzero_variance": 1,
    }
    assert overview["diagnostics"]["zero_variance_rate"]["value"] == pytest.approx(
        2 / 3
    )
    assert overview["diagnostics"]["truncation_rate"]["value"] == pytest.approx(1 / 24)
    token = overview["diagnostics"]["token_entropy_nats"]
    assert token["value"] == pytest.approx((2.25 + 6 + 8) / 3)
    assert overview["diagnostics"]["token_entropy_reasoning_nats"]["value"] is None
    assert result.summary["by_kind"]["shot"]["questions"] == 1
    assert result.summary["by_question_type"]["interval_shot_count"]["questions"] == 1
    assert result.scored[3].grade.category == ("failure", "truncated")

    # A token entropy file for the same IDs from a different raw stream is stale.
    write_jsonl(tmp_path / "completions.jsonl", rows)
    with pytest.raises(ValueError, match="belongs to a different"):
        evaluate_run(tmp_path, questions, manifest_sha256=SHA, entropy_dir=entropy)


@pytest.mark.parametrize(
    ("fault", "message"),
    [
        ("duplicate", "Duplicate or out-of-range"),
        ("missing question", "Missing sample indices"),
        ("different split", "Unexpected completion"),
        ("different prompt", "Prompt tokens changed"),
        ("different roster", "generation selection"),
        ("different manifest", "generation manifest"),
        ("stale generation stats", "differ from a completed run"),
    ],
)
def test_saved_run_rejects_incomplete_or_mixed_inputs(
    tmp_path: Path, fault: str, message: str
) -> None:
    questions, rows = _run_data(tmp_path)
    manifest_sha256 = SHA
    if fault == "duplicate":
        rows.append(rows[0])
    elif fault == "missing question":
        rows = rows[8:]
    elif fault == "different split":
        rows[0]["split"] = "train"
    elif fault == "different prompt":
        rows[0]["prompt_token_count"] = 77
    elif fault == "different roster":
        questions.pop()
    elif fault == "stale generation stats":
        (tmp_path / "run_stats.json").write_text(
            json.dumps({"status": "completed", "completions_sha256": SHA}),
            encoding="utf-8",
        )
    else:
        manifest_sha256 = "b" * 64
    write_jsonl(tmp_path / "completions.jsonl", rows)
    with pytest.raises(ValueError, match=message):
        evaluate_run(tmp_path, questions, manifest_sha256=manifest_sha256)


def test_db_qa_keeps_typed_answers_and_contact_tool_grading() -> None:
    contact = _db(
        AnswerSpec(
            answer_type="contact_a1",
            answer_bucket="shot",
            value={
                "status": "resolved",
                "kind": "shot",
                "subtype": "groundstroke_forehand",
            },
        )
    )
    grade = grade_text(contact, _xml(), truncated=False)
    assert (
        grade.exact_correct and grade.reward is not None and grade.reward.reward == 1.0
    )
    assert grade.category == ("resolved", "shot", "groundstroke_forehand")
    invalid = grade_text(contact, _xml(subtype="unlisted"), truncated=False)
    assert invalid.failure == "invalid_label"
    seconds = _db(
        AnswerSpec(
            answer_type="seconds",
            value=1.0,
            unit="s",
            tolerance=0.125,
            answer_bucket="1",
        )
    )
    decimal = grade_text(seconds, f"{THOUGHT}1.0625 s", truncated=False)
    wrapped = grade_text(seconds, f'{THOUGHT}{{"answer":1.1875}}', truncated=False)
    assert decimal.category == 1.0 and decimal.exact_correct
    assert wrapped.category == 1.25 and not wrapped.exact_correct
    enum = _db(
        AnswerSpec(
            answer_type="enum",
            value="inside",
            allowed_values=("inside", "outside"),
            answer_bucket="inside",
        )
    )
    normalized = grade_text(enum, f"{THOUGHT}'Inside!'", truncated=False)
    assert normalized.category == "inside" and normalized.exact_correct


def test_bootstrap_draws_clusters_and_retains_question_weighting() -> None:
    correct = [_a1(str(i), "many-questions") for i in range(8)]
    wrong = _a1("wrong", "single-question")
    rows = [
        summarize_question(q, [grade_text(q, _xml(), truncated=False)] * 8)
        for q in correct
    ]
    rows.append(
        summarize_question(
            wrong, [grade_text(wrong, "incomplete", truncated=False)] * 8
        )
    )
    report = summarize(rows, bootstrap=Bootstrap(replicates=200, seed=17))
    estimate = report["overall"]["scores"]["a1_exact"]["pass@1"]
    assert estimate == {
        "clusters": 2,
        "questions": 9,
        "value": 8 / 9,
        "ci95": [0.0, 1.0],
    }
    valid = report["overall"]["scores"]["a1_exact"]["answer_entropy_valid_nats"]
    assert valid == {"clusters": 1, "questions": 8, "value": 0.0, "ci95": None}


def test_standard_n64_uses_eight_disjoint_groups() -> None:
    question = _a1("standard", "clip-1")
    correct = grade_text(question, _xml(), truncated=False)
    incomplete = grade_text(question, "incomplete", truncated=True)
    metrics = summarize_question(
        question, [incomplete] * 8 + [correct] * 8 + [incomplete] * 48
    )
    scores = metrics.scores["a1_subtype"]
    assert scores["pass@1"] == 1 / 8
    assert scores["pass@64"] == scores["cover@0.10"] == 1.0
    assert scores["cover@0.25"] == 0.0
    assert (
        metrics.reward_groups
        == ("all_incorrect", "all_correct") + ("all_incorrect",) * 6
    )


def test_train_step_mean_reproduces_both_ppo_epochs_and_short_step() -> None:
    updates = [
        {
            "step": step,
            "ppo_epoch": epoch,
            "prompts": count,
            "skipped_zero_var_groups": skip,
            "zero_var_group_rate": rate,
        }
        for step, epoch, count, skip, rate in [
            (5, 1, 2, 1, 0.5),
            (6, 1, 1, 0, 0),
            (7, 2, 2, 0, 0),
            (8, 2, 1, 1, 1),
        ]
    ]
    result = verify_steps(
        indices=[0, 1, 2],
        skipped_by_index={0: True, 1: False, 2: False},
        round_seed=0,
        step_start=4,
        prompts_per_step=2,
        ppo_epochs=2,
        updates=updates,
    )
    assert result == {
        "steps_matched": 4,
        "recomputed_step_mean": 0.375,
        "logged_step_mean": 0.375,
        "unweighted_prompt_group_rate": 1 / 3,
    }
