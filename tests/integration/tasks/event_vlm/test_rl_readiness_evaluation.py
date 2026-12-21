import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from src.tasks.event_vlm.db_qa.schema import AnswerSpec, DbQaRecord
from src.tasks.event_vlm.db_qa.scoring import score_answer
from src.tasks.event_vlm.rl_readiness import __main__ as cli
from src.tasks.event_vlm.rl_readiness import manifest as fixed_val
from src.tasks.event_vlm.rl_readiness.__main__ import main
from src.tasks.event_vlm.rl_readiness.aggregation import (
    Bootstrap,
    summarize,
    summarize_question,
)
from src.tasks.event_vlm.rl_readiness.evaluate import (
    ENTROPY_VERSION_V1,
    EvaluationResult,
    evaluate_run,
)
from src.tasks.event_vlm.rl_readiness.grading import Question, grade_text
from src.tasks.event_vlm.rl_readiness.reanalyze_4018 import verify_steps
from src.tasks.event_vlm.rl_readiness.records import (
    GENERATION_PROFILE_V1,
    GENERATION_PROFILE_V2,
    CompletionRecord,
    question_ids_sha256,
    token_ids_sha256,
)
from src.tasks.event_vlm.schema import (
    Asset,
    Candidate,
    ContactLabel,
    FrameClock,
    GroundTruth,
    TargetView,
    Window,
    WindowView,
)
from src.tasks.event_vlm.sft import INPUT_PINS, VERSION
from src.tasks.event_vlm.sft.chat import make_example
from src.tasks.event_vlm.sft.release import SCHEMA
from src.tasks.event_vlm.web_events import SPLIT_USES
from src.utils.io import write_json_atomic, write_jsonl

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


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_a1(root: Path, *, subtype: str = "groundstroke_forehand") -> str:
    asset = Asset(path="unused.mp4", sha256=SHA)
    clock = FrameClock(time_base=(1, 20), first_pts=0, pts_step=1)
    view = WindowView(
        camera_id="cam0",
        source=asset,
        video=asset,
        source_clock=clock,
        window_clock=clock,
        size=(80, 48),
    )
    rows = []
    for index, qid in enumerate(("same", "unresolved"), start=1):
        clip = f"clip-{index}"
        truth = GroundTruth(
            event_id=qid,
            original_frame=0,
            kind="shot",
            subtype=subtype,
            annotation_status="certain" if index == 1 else "uncertain",
        )
        candidate = Candidate(
            clip_id=clip,
            candidate_id=qid,
            split="val",
            source="oracle_gt",
            original_frame=0,
            original_fps=(20, 1),
            ground_truth=truth,
            camera_views=(TargetView(camera_id="cam0", pts=0, time_base=(1, 20)),),
        )
        window = Window(
            candidate_id=qid,
            clip_id=clip,
            split="val",
            original_fps=(20, 1),
            clip_frames=2,
            source_start=0,
            source_stop=2,
            target_frame=0,
            camera_views=(view,),
        )
        rows.append(make_example(candidate, window).model_dump(mode="json"))
    examples = write_jsonl(root / "val/examples.jsonl", rows)
    manifest = root / "manifest.json"
    write_json_atomic(
        manifest,
        {
            "schema_version": SCHEMA,
            "version": VERSION,
            "inputs": INPUT_PINS,
            "partitions": {
                "val": {
                    "use": SPLIT_USES["val"],
                    "examples": {
                        "path": "val/examples.jsonl",
                        "sha256": _digest(examples),
                    },
                }
            },
        },
    )
    return _digest(manifest)


def _write_db(root: Path, *, answer: int = 4) -> str:
    row = DbQaRecord.model_validate(
        {
            "question_id": "same",
            "variant_id": "variant",
            "question_type": "interval_shot_count",
            "split": "val",
            "dataset_id": "db",
            "video_id": "video",
            "clip_id": "clip",
            "match_point_key": "point-1",
            "target_frames": [0],
            "question": "How many shots?",
            "answer": {"answer_type": "integer", "value": answer, "answer_bucket": "4"},
            "window": {
                "clip_id": "clip",
                "start_frame": 0,
                "stop_frame": 2,
                "start_global_sec": 0,
                "stop_global_sec": 0.1,
                "extends_beyond_clip_end": False,
                "fps": 20,
                "sampling_mode": "uniform",
                "sample_frames": [0],
                "sample_relative_sec": [0],
                "camera_ids": ["cam0", "cam1"],
                "camera_origins": {
                    cam: {
                        "camera_id": cam,
                        "offset_sec": 0,
                        "source_fps": 20,
                        "source_frame_start": 0,
                        "source_frame_end": 2,
                    }
                    for cam in ("cam0", "cam1")
                },
                "camera_physical_frame_spans": {"cam0": [0, 2], "cam1": [0, 2]},
                "layout": "separate",
                "cell_size": [80, 48],
                "composed_size": [80, 48],
                "estimated_video_tokens": 2,
            },
            "snapshot_sha256": SHA,
            "v4_manifest_sha256": SHA,
            "provenance_tier": "tier1_direct",
            "provenance_tags": ["fixture"],
            "evidence": [
                {
                    "table": "points",
                    "row_id": 1,
                    "role": "answer",
                    "provenance": "fixture",
                }
            ],
        }
    )
    return _digest(write_jsonl(root / "db-qa.jsonl", [row.model_dump(mode="json")]))


def _evaluate_fixture(root: Path, entropy_dir: Path | None = None) -> EvaluationResult:
    return evaluate_run(
        root,
        manifest_path=root / "val-manifest.json",
        a1_dataset=root / "a1",
        db_qa_jsonl=root / "db-qa.jsonl",
        entropy_dir=entropy_dir,
    )


def _run_data(
    root: Path, generation_profile: str = GENERATION_PROFILE_V1
) -> list[dict[str, Any]]:
    questions = [
        _a1("same", "clip-1"),
        _a1("unresolved", "clip-2", status="unresolved"),
        _db(AnswerSpec(answer_type="integer", value=4, answer_bucket="4")),
    ]
    manifest = root / "val-manifest.json"
    write_json_atomic(
        manifest,
        {
            "schema_version": "event_vlm.rl_readiness.val.v1",
            "split": "val",
            "a1_manifest_sha256": _write_a1(root / "a1"),
            "db_qa_jsonl_sha256": _write_db(root),
            "question_counts": {"a1": 2, "db_qa": 1},
            "smoke": {
                "question_ids": {"a1": ["same", "unresolved"], "db_qa": ["same"]},
                "question_ids_sha256": question_ids_sha256(q.key for q in questions),
            },
        },
    )
    (root / "run_request.json").write_text(
        json.dumps(
            {
                "generation_profile_version": generation_profile,
                "manifest_sha256": _digest(manifest),
                "model_files_sha256": SHA,
                "seed": 0,
                "split": "val",
                "subset": "smoke",
                "samples_per_question": 8,
                "question_ids_sha256": question_ids_sha256(q.key for q in questions),
                **(
                    {
                        "sampling": {"max_tokens": 5120},
                        "engine": {"max_model_len": 11920},
                    }
                    if generation_profile == GENERATION_PROFILE_V2
                    else {}
                ),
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
    return rows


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
                "entropy_version": ENTROPY_VERSION_V1,
            }
        ),
        encoding="utf-8",
    )
    return entropy


def test_quarter_score_reconstructs_the_roster_and_checks_its_pin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = _run_data(tmp_path)
    path = tmp_path / "val-manifest.json"
    manifest = json.loads(path.read_bytes())
    manifest["pilot"] = {"question_ids": {"a1": ["same"], "db_qa": ["same"]}}
    write_json_atomic(path, manifest)
    digest = question_ids_sha256([("a1", "same"), ("db_qa", "same")])
    request_path = tmp_path / "run_request.json"
    request = json.loads(request_path.read_bytes())
    request.update(
        subset="quarter", manifest_sha256=_digest(path), question_ids_sha256=digest
    )
    write_json_atomic(request_path, request)
    write_jsonl(
        tmp_path / "completions.jsonl", [r for r in rows if r["question_id"] == "same"]
    )
    with pytest.raises(ValueError, match="fixed val quarter"):
        _evaluate_fixture(tmp_path)
    monkeypatch.setattr(fixed_val, "QUARTER_QUESTION_IDS_SHA256", digest)
    summary = _evaluate_fixture(tmp_path).summary
    assert summary["overall"]["questions"] == 2
    assert summary["overall"]["completions"] == 16
    request["question_ids_sha256"] = manifest["smoke"]["question_ids_sha256"]
    write_json_atomic(request_path, request)
    with pytest.raises(ValueError, match="roster differs"):
        _evaluate_fixture(tmp_path)


def test_score_command_writes_joined_metrics_and_scored_completions(
    tmp_path: Path,
) -> None:
    rows = _run_data(tmp_path)
    entropy = _entropy_artifact(tmp_path, rows)
    output = tmp_path / "scored"
    main([*_score_args(tmp_path, output), "--entropy-dir", str(entropy)])
    summary = json.loads((output / "summary.json").read_bytes())
    scored_bytes = (output / "scored_completions.jsonl").read_bytes()
    assert len(scored_bytes.splitlines()) == 24
    assert (
        summary["scored_completions_sha256"] == hashlib.sha256(scored_bytes).hexdigest()
    )
    assert summary["run_request"]["manifest_sha256"] == _digest(
        tmp_path / "val-manifest.json"
    )
    assert summary["entropy_request"]["entropy_version"] == ENTROPY_VERSION_V1
    assert summary["overall"]["scores"]["a1_subtype"]["pass@1"]["value"] == 0.5
    original = (output / "summary.json").read_bytes()
    main([*_score_args(tmp_path, output), "--entropy-dir", str(entropy), "--resume"])
    assert (output / "summary.json").read_bytes() == original
    path = output / "scored_completions.jsonl"
    path.write_bytes(scored_bytes[:-1])
    with pytest.raises(ValueError, match="Saved score differs"):
        main(
            [*_score_args(tmp_path, output), "--entropy-dir", str(entropy), "--resume"]
        )
    assert path.read_bytes() == scored_bytes[:-1]


@pytest.mark.parametrize(
    "generation_profile", [GENERATION_PROFILE_V1, GENERATION_PROFILE_V2]
)
def test_pipeline_restarts_after_entropy_failure_and_joins_real_scores(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    generation_profile: str,
) -> None:
    rows = _run_data(tmp_path, generation_profile)
    source_entropy = _entropy_artifact(tmp_path, rows)
    output = tmp_path / "pipeline"
    generator = tmp_path / "venv-python"
    generator.symlink_to(sys.executable)
    monkeypatch.setattr(cli, "MANIFEST_PATH", tmp_path / "val-manifest.json")
    calls: list[str] = []
    interrupted = True

    def spawn(
        command: list[str], *, env: dict[str, str] | None = None, **_: Any
    ) -> Any:
        if command[0] == "rclone":
            assert command[-2:] == [str(output), "gdrive:eval/pilot"]
            calls.append("publish")
            return subprocess.CompletedProcess(command, 0)
        assert command[1:3] == ["-m", "src.tasks.event_vlm.rl_readiness"]
        stage = command[3]
        calls.append(stage)
        if stage == "generate":
            assert command[0] == str(generator)
            assert command[command.index("--question-batch-size") + 1] == "2"
            assert (
                command[command.index("--generation-profile") + 1] == generation_profile
            )
            target = output / "generation"
            target.mkdir(exist_ok=True)
            for name in ("run_request.json", "completions.jsonl"):
                if not (target / name).exists():
                    shutil.copyfile(tmp_path / name, target / name)
        elif stage == "token-entropy":
            assert command[0] == sys.executable
            assert "--resume" in command
            assert command[command.index("--generation-dir") + 1] == str(
                output / "generation"
            )
            if interrupted:
                return subprocess.CompletedProcess(command, 17)
            shutil.copytree(source_entropy, output / "entropy")
        else:
            assert stage == "score"
            assert env is not None and env["CUDA_VISIBLE_DEVICES"] == ""
            main(command[3:])
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(subprocess, "run", spawn)
    args = [
        "run",
        "--dataset",
        str(tmp_path / "a1"),
        "--inputs",
        str(tmp_path),
        "--db-qa-jsonl",
        str(tmp_path / "db-qa.jsonl"),
        "--db-qa-bundle",
        str(tmp_path),
        "--cache",
        str(tmp_path),
        "--generation-python",
        str(generator),
        "--output",
        str(output),
        "--drive-output",
        "gdrive:eval/pilot",
    ]
    if generation_profile == GENERATION_PROFILE_V2:
        args.extend(["--generation-profile", GENERATION_PROFILE_V2])
    with pytest.raises(SystemExit) as error:
        main(args)
    assert error.value.code == 17
    assert calls == ["generate", "publish", "token-entropy"]
    records = output / "generation" / "completions.jsonl"
    original = records.read_bytes()
    original_mtime = records.stat().st_mtime_ns
    assert not (output / "scored").exists()

    interrupted = False
    calls.clear()
    main(args)
    assert calls == [
        "generate",
        "publish",
        "token-entropy",
        "publish",
        "score",
        "publish",
    ]
    assert records.read_bytes() == original
    assert records.stat().st_mtime_ns == original_mtime
    summary = json.loads((output / "scored" / "summary.json").read_bytes())
    assert summary["run_request"]["generation_profile_version"] == generation_profile
    if generation_profile == GENERATION_PROFILE_V2:
        diagnostics = summary["generation_diagnostics"]
        assert diagnostics["overall"]["output_tokens"]["counts"] == {"1": 3, "3": 21}
        assert diagnostics["overall"]["truncation_rate"] == pytest.approx(1 / 24)
        assert diagnostics["db_qa"]["truncated_completions"] == 0
    else:
        assert "generation_diagnostics" not in summary
    assert summary["overall"]["scores"]["a1_subtype"]["pass@1"]["value"] == 0.5
    assert summary["entropy_sha256"] == _digest(source_entropy / "entropy.jsonl")
    attempts = json.loads((output / "pipeline_metrics.json").read_bytes())["attempts"]
    assert attempts[0]["entropy"]["exit_code"] == 17
    assert attempts[1]["scoring"]["exit_code"] == 0


def _score_args(root: Path, output: Path) -> list[str]:
    return [
        "score",
        "--run-dir",
        str(root),
        "--manifest",
        str(root / "val-manifest.json"),
        "--a1-dataset",
        str(root / "a1"),
        "--db-qa-jsonl",
        str(root / "db-qa.jsonl"),
        "--output-dir",
        str(output),
    ]


@pytest.mark.parametrize("source", ["a1_release", "a1_examples", "db_qa"])
def test_score_rejects_changed_references_with_the_same_ids(
    tmp_path: Path, source: str
) -> None:
    _run_data(tmp_path)
    if source == "db_qa":
        _write_db(tmp_path, answer=5)
    else:
        a1 = tmp_path / "a1"
        manifest = a1 / "manifest.json"
        pinned = manifest.read_bytes()
        _write_a1(a1, subtype="groundstroke_backhand")
        if source == "a1_examples":
            manifest.write_bytes(pinned)
    output = tmp_path / "scored"
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        main(_score_args(tmp_path, output))
    assert not output.exists()


@pytest.mark.parametrize("count", [0, 2])
def test_score_rejects_entropy_that_omits_generated_positions(
    tmp_path: Path, count: int
) -> None:
    rows = _run_data(tmp_path)
    entropy = _entropy_artifact(tmp_path, rows)
    path = entropy / "entropy.jsonl"
    stats = [json.loads(line) for line in path.read_bytes().splitlines()]
    sample = stats[1]  # It has three generated tokens.
    partial = {
        "token_count": count,
        "sum_nats": 2 * count,
        "mean_nats": 2 if count else None,
    }
    sample.update(total=partial, answer=partial)
    write_jsonl(path, stats)
    with pytest.raises(ValueError, match="invalid token count"):
        _evaluate_fixture(tmp_path, entropy)


def test_saved_run_preserves_grading_denominators_and_joins_entropy(
    tmp_path: Path,
) -> None:
    rows = _run_data(tmp_path)
    entropy = _entropy_artifact(tmp_path, rows)
    result = _evaluate_fixture(tmp_path, entropy)
    overview = result.summary["overall"]
    tasks = result.summary["by_task"]
    assert tasks["a1"]["questions"] == 2
    assert tasks["a1"]["diagnostics"]["zero_variance_rate"]["value"] == 0.5
    assert tasks["a1"]["diagnostics"]["zero_variance_rate"]["ci95"] == [0, 1]
    assert tasks["db_qa"] == result.summary["by_source"]["db_qa"]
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
    for mode in ("a1_kind", "a1_subtype"):
        assert scores[mode]["token_entropy_nats"] == {
            "value": 2.25,
            "questions": 1,
            "clusters": 1,
            "ci95": None,
        }
    assert scores["a1_exact"]["token_entropy_nats"] == {
        "value": (2.25 + 6) / 2,
        "questions": 2,
        "clusters": 2,
        "ci95": [2.25, 6.0],
    }
    assert scores["db_qa"]["token_entropy_answer_nats"]["value"] == 8.0
    assert result.summary["by_kind"]["shot"]["questions"] == 1
    assert result.summary["by_question_type"]["interval_shot_count"]["questions"] == 1
    assert result.scored[3].grade.category == ("failure", "truncated")

    # A token entropy file for the same IDs from a different raw stream is stale.
    write_jsonl(tmp_path / "completions.jsonl", rows)
    with pytest.raises(ValueError, match="belongs to a different"):
        _evaluate_fixture(tmp_path, entropy)


@pytest.mark.parametrize(
    ("fault", "message"),
    [
        ("duplicate", "Duplicate or out-of-range"),
        ("missing question", "Missing sample indices"),
        ("different split", "Unexpected completion"),
        ("different prompt", "Prompt tokens changed"),
        ("different roster", "generation selection"),
        ("different manifest", "SHA-256 mismatch"),
        ("stale generation stats", "differ from a completed run"),
    ],
)
def test_saved_run_rejects_incomplete_or_mixed_inputs(
    tmp_path: Path, fault: str, message: str
) -> None:
    rows = _run_data(tmp_path)
    if fault == "duplicate":
        rows.append(rows[0])
    elif fault == "missing question":
        rows = rows[8:]
    elif fault == "different split":
        rows[0]["split"] = "train"
    elif fault == "different prompt":
        rows[0]["prompt_token_count"] = 77
    elif fault == "different roster":
        path = tmp_path / "run_request.json"
        request = json.loads(path.read_bytes())
        request["question_ids_sha256"] = SHA
        write_json_atomic(path, request)
    elif fault == "stale generation stats":
        (tmp_path / "run_stats.json").write_text(
            json.dumps({"status": "completed", "completions_sha256": SHA}),
            encoding="utf-8",
        )
    else:
        (tmp_path / "val-manifest.json").write_text("{}", encoding="utf-8")
    write_jsonl(tmp_path / "completions.jsonl", rows)
    with pytest.raises(ValueError, match=message):
        _evaluate_fixture(tmp_path)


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
    above = grade_text(seconds, f"{THOUGHT}1.0625001 s", truncated=False)
    below = grade_text(seconds, f'{THOUGHT}{{"answer":1.0624999}}', truncated=False)
    assert decimal.category == 1.0 and decimal.exact_correct
    assert above.category == 1.125 and above.exact_correct
    assert below.category == 1.0 and below.exact_correct
    assert seconds.db_qa_answer is not None
    assert score_answer(seconds.db_qa_answer, "1.0625001 s") == (
        True,
        False,
        0.0625,
        1.0625,
    )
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
