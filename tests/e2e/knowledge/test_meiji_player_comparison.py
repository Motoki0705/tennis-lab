from __future__ import annotations

import csv
import hashlib
import json
import runpy
import sys
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from src.utils.checksum import FileIntegrityError
from src.utils.inference_benchmark import BenchmarkProtocol
from src.utils.inference_benchmark_inputs import TimingSchedule
from tests.support.meiji_comparison import _timing_report

RUN = (
    Path(__file__).resolve().parents[3]
    / "knowledge/runs/run-meiji-player-model-comparison"
)


def _pin(path: Path) -> dict[str, Any]:
    return {"path": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


@pytest.fixture
def comparison_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    main = runpy.run_path(str(RUN / "compare_conditions.py"))["main"]
    schedule = TimingSchedule(
        BenchmarkProtocol(batch_sizes=(1, 2)),
        tuple((f"image-{index}",) for index in range(96)),
        "c" * 64,
    )
    fixed = SimpleNamespace(
        manifest={"id": "fixed-speed"}, schedule=lambda *_: schedule
    )
    monkeypatch.setitem(
        main.__globals__, "PinnedBenchmarkInputs", lambda *_args, **_kwargs: fixed
    )
    monkeypatch.setitem(main.__globals__, "REPO_ROOT", tmp_path)
    speed_manifest = tmp_path / "manifest.json"
    timing_protocol = tmp_path / "timing-protocol.json"
    speed_manifest.write_text('{"id": "fixed-speed"}')
    timing_protocol.write_text(json.dumps(asdict(schedule.protocol)))
    evidence: dict[str, Any] = {
        "speed_input": {
            **_pin(speed_manifest),
            "timing_protocol": _pin(timing_protocol),
            "id": "fixed-speed",
        },
        "evaluation": {
            "id": "fixed-cohort",
            "sha256": "a" * 64,
            "images": 5,
            "eligible_boxes": 10,
            "scorer_commit": "pinned",
        },
    }
    index = tmp_path / "comparison-evidence.json"
    output = tmp_path / "output"

    def run(case: dict[str, Any]) -> dict[str, str]:
        index.write_text(json.dumps({**evidence, "conditions": [case]}))
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "compare_conditions.py",
                "--artifacts",
                str(tmp_path),
                "--evidence",
                str(index),
                "--output",
                str(output),
                "--tables-only",
            ],
        )
        main()
        with (output / "conditions.csv").open(newline="") as handle:
            return next(
                row
                for row in csv.DictReader(handle)
                if (row["model_id"], row["backend"])
                == (case["model_id"], case["backend"])
            )

    return run, evidence, schedule


def test_cli_pins_the_speed_report_and_keeps_separate_batches(
    tmp_path: Path, comparison_cli
) -> None:
    run, evidence, schedule = comparison_cli
    speed, cohort = evidence["speed_input"], evidence["evaluation"]
    raw = _timing_report(schedule, speed["sha256"], speed["timing_protocol"]["sha256"])
    timing = tmp_path / "timing.json"
    timing.write_text(json.dumps(raw))
    predictions = tmp_path / "predictions.jsonl"
    predictions.write_text("fixture")
    accuracy = tmp_path / "accuracy.json"
    accuracy.write_text(
        json.dumps(
            {
                "condition": {
                    "model_id": "dino-swin-l",
                    "backend": "pt16",
                    "has_pose": False,
                    "benchmark_id": cohort["id"],
                    "manifest_sha256": cohort["sha256"],
                },
                "scorer_commit": cohort["scorer_commit"],
                "image_batch_size": 2,
                "predictions_sha256": _pin(predictions)["sha256"],
                "score": {
                    "images": cohort["images"],
                    "overall": {
                        "detection": {
                            "references": cohort["eligible_boxes"],
                            "recall_by_iou": {"0.50": 0.9, "0.75": 0.7},
                            "recall_by_min_score": {"0.5": {"0.50": 0.8}},
                        },
                        "pose": {"with_detection_coverage": {}},
                    },
                    "by_size": {
                        "small": {"detection": {"recall_by_iou": {"0.50": 0.6}}}
                    },
                },
            }
        )
    )
    case = {
        "model_id": "dino-swin-l",
        "backend": "pt16",
        "accuracy": {**_pin(accuracy), "batch_size": 2},
        "predictions": _pin(predictions),
        "timing": _pin(timing),
    }
    row = run(case)
    assert (
        row["accuracy_batch_size"],
        row["speed_batch_size"],
        row["stage_p50_ms"],
    ) == ("2", "1", "12.0")
    raw["summary"]["stage_wall"]["p50_ms_per_item"] = 1.0
    timing.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="SHA-256 differs from the pin"):
        run(case)


@pytest.mark.parametrize(
    "log_state",
    ["terminal", "missing", "nonterminal", "wrong_condition", "success_exit"],
)
def test_cli_requires_the_pinned_terminal_log_for_infeasible_condition(
    tmp_path: Path, comparison_cli, log_state: str
) -> None:
    run, evidence, _ = comparison_cli
    model, backend = "rtdetrv4-l", "trt16-fp32attn"
    log = tmp_path / "diagnosis.log"
    log_model = "rtdetrv4-x" if log_state == "wrong_condition" else model
    line = f"{log_model}/{backend} infeasible (8 cases) at outputs/diagnosis.json\n"
    exit_code = 0 if log_state == "success_exit" else 1
    log.write_text(
        line + ("" if log_state == "nonterminal" else f"exit_code={exit_code}\n")
    )
    report = tmp_path / "diagnosis.json"
    report.write_text(
        json.dumps(
            {
                "model_id": model,
                "condition": backend,
                "status": "infeasible",
                "accuracy_manifest_sha256": evidence["evaluation"]["sha256"],
                "speed_manifest_sha256": evidence["speed_input"]["sha256"],
            }
        )
    )
    condition = {
        "model_id": model,
        "backend": backend,
        "failure": {
            "reason": "NaN before postprocessing",
            "report": _pin(report),
            "log": _pin(log),
        },
    }
    if log_state == "missing":
        log.unlink()
        with pytest.raises(FileIntegrityError, match="diagnosis.log"):
            run(condition)
    elif log_state != "terminal":
        with pytest.raises(ValueError, match="Terminal log does not record a failure"):
            run(condition)
    else:
        row = run(condition)
        assert (row["accuracy_status"], row["speed_status"]) == (
            "infeasible",
            "infeasible",
        )
        assert (
            row["accuracy_batch_size"],
            row["speed_batch_size"],
            row.get("stage_p50_ms", ""),
        ) == ("", "", "")
