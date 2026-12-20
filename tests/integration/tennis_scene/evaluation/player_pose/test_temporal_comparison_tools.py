import json
from pathlib import Path

import numpy as np
import pytest

from src.tennis_scene.evaluation.player_pose.scoring import (
    FrameKey,
    Predictions,
)
from src.utils.checksum import dual_sha256
from tests.support.tennis_scene.temporal_comparison import tools as tools


def _pin(root: Path, path: Path) -> dict[str, str | int]:
    return {
        "path": str(path.relative_to(root)),
        "sha256": dual_sha256(path),
        "bytes": path.stat().st_size,
    }


def test_codino_stage_copies_pins_then_reads_without_the_producer(
    tools, tmp_path, monkeypatch
):
    source, copied = tmp_path / "foreign", tmp_path / "ours"
    key = FrameKey("clip", "cam3", 282)
    pred = Predictions(
        np.array([[1, 2, 3, 4]], np.float32), np.array([0.51], np.float32)
    )
    archive, protocol = tools.baseline_inputs, tools.protocol
    writer = protocol.prediction_rows
    pt16, jobs = {}, []
    recall = {"0.50": 1.0, "0.75": 0.0}
    for model, backend in archive.CODINO_CONDITIONS:
        header = writer.PredictionHeader(
            protocol.EVALUATION_ID, protocol.EVALUATION_SHA256, model, backend, False
        )
        case = source / model / backend
        pred_path = case / "predictions.jsonl"
        writer.write_predictions(pred_path, header, {key: pred}, expected_frames={key})
        pred_pin = _pin(source, pred_path)
        receipt = case / "accuracy.json"
        receipt.write_text(
            json.dumps(
                {
                    "predictions_sha256": pred_pin["sha256"],
                    "condition": header.as_json(),
                    "runtime": {"batch_size": 1},
                    "score_cutoff": None,
                    "score": {"overall": {"detection": {"recall_by_iou": recall}}},
                }
            )
        )
        pt16[model] = {"predictions": pred_pin, "accuracy": {"recall_by_iou": recall}}
        jobs.append(
            {
                "stage": "pt16-accuracy",
                "model": model,
                "exit_code": 0,
                "queue_state": "done",
                "receipt": _pin(source, receipt),
                "job_id": f"job-{model}",
            }
        )
    evidence = tmp_path / "source-evidence.json"
    payload = json.dumps(
        {
            "benchmark_manifest_sha256": protocol.EVALUATION_SHA256,
            "accuracy_images": protocol.EVALUATION_IMAGES,
            "eligible_reference_boxes": protocol.EVALUATION_BOXES,
            "execution_head": "d" * 40,
            "pt16": pt16,
            "queue_jobs": jobs,
        }
    ).encode()
    evidence.write_bytes(payload)
    monkeypatch.setattr(archive, "CODINO_EVIDENCE_SHA256", dual_sha256(evidence))
    monkeypatch.setattr(archive.subprocess, "check_output", lambda args: payload)
    archive.stage_codino(source, copied)
    assert (copied / "codino-swin-l/pt16/predictions.jsonl").read_bytes() == (
        source / "codino-swin-l/pt16/predictions.jsonl"
    ).read_bytes()
    (source / "codino-swin-l/pt16/predictions.jsonl").write_bytes(b"changed upstream")
    rows = archive.open_baseline("codino-swin-l", "pt16", {key}, source, codino=copied)
    assert rows.predictions[key].boxes_xyxy.tolist() == [[1, 2, 3, 4]]
    assert rows.evidence["added_score_cutoff"] is None
    assert rows.evidence["soft_nms_min_decayed_score"] == 0.001
    with pytest.raises(ValueError, match="SHA-256"):
        archive.stage_codino(source, tmp_path / "invalid")
    assert not (tmp_path / "invalid").exists()


def test_quiet_wait_and_round_two_reverse_order_share_the_total_budget(
    tools, monkeypatch, tmp_path
):
    runner = tools.paired_speed
    observed = []
    monkeypatch.setattr(
        runner,
        "_cpu_intervals",
        lambda stop, limit: iter(
            {"seconds": 2.0, "external_cpu_cores": cores}
            for cores in [8.0] * 15 + [2.0] * 15
        ),
    )
    assert runner.wait_for_quiet(300)["status"] == "quiet"
    assert runner.wait_for_quiet(29)["status"] == "budget_exhausted"

    def wait(limit):
        observed.append(limit)
        return {"wait_seconds": limit}

    monkeypatch.setattr(runner, "wait_for_quiet", wait)
    monkeypatch.setattr(
        runner,
        "_run_attempt",
        lambda root, name, job, plan: {"condition": name, "status": "ok"},
    )
    plan = {"conditions": ["A", "B", "C"]}
    assert runner.run_reverse_suite(
        tmp_path / "suite", "job", plan, {"job_id": "accuracy"}
    )
    report = json.loads((tmp_path / "suite/suite.json").read_bytes())
    assert observed == [1800, 300, 300, 300, 0, 0, 0]
    assert report["total_wait_seconds"] == 2700
    assert [row["condition"] for row in report["rounds"][1]["conditions"]] == [
        "C",
        "B",
        "A",
    ]


def test_resume_preserves_success_and_pareto_rejects_mixed_job_ids(
    tools, tmp_path, monkeypatch
):
    runner = tools.paired_speed
    control, temporal = "dino-swin-l/pt16", "taq-pt16-stride1"
    plan = {
        "conditions": [control, temporal],
        "execution_head": "e" * 40,
        "manifest_sha256": "a" * 64,
        "steady_ids_sha256": "b" * 64,
    }
    calls: list[tuple[str, str]] = []

    def fake_attempt(root, name, job, _plan):
        calls.append((name, job))
        result = {
            "condition": name,
            "job_id": job,
            "attempt": f"{name}-{job}",
            "load": {"status": "clean"},
        }
        if job == "first" and name == temporal:
            return {**result, "status": "failed"}
        stats = {
            "items": 300,
            "samples": 300,
            "p50_ms_per_item": 23.0 if name == control else 31.0,
        }
        path = root / name / "receipt.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema": "meiji_contiguous_control_speed_v1"
            if name == control
            else "meiji_temporal_detection_speed_v1",
            "condition": name,
            "manifest_sha256": plan["manifest_sha256"],
            "environment": {
                "execution_head": plan["execution_head"],
                "execution_tracked_changes": False,
            },
            "short": {
                "samples": [None] * 390,
                "steady": {
                    "ordered_ids_sha256": plan["steady_ids_sha256"],
                    "summary": {"stage_wall": stats},
                },
            },
        }
        path.write_text(json.dumps(payload))
        return {
            **result,
            "status": "ok",
            "receipt": _pin(root, path),
            "stage_wall": stats,
        }

    monkeypatch.setattr(runner, "_run_attempt", fake_attempt)
    assert not runner.run_suite(tmp_path, "first", plan)
    assert runner.run_suite(tmp_path, "second", plan)
    assert calls == [(control, "first"), (temporal, "first"), (temporal, "second")]
    suite = tmp_path / "suite.json"
    with pytest.raises(ValueError, match="Select one job ID"):
        tools.pareto.read_suite(suite, None)
    assert tools.pareto.read_suite(suite, "first") == (
        "first",
        {control: 23.0},
        {temporal: "different_job"},
    )
    with pytest.raises(ValueError, match="original code"):
        runner.run_suite(tmp_path, "third", {**plan, "manifest_sha256": "c" * 64})


def test_production_speed_preserves_a_contended_case_outside_the_frontier(
    tools, tmp_path, monkeypatch
):
    compare = tools.compare_pt16
    condition = "codino-vit-l/pt16"
    root = tmp_path / "paired"
    folder = root / condition / "attempt-001"
    folder.mkdir(parents=True)
    clock = {
        "p50_ms_per_item": 615.0,
        "p95_ms_per_item": 780.0,
        "samples": 300,
        "items": 300,
    }
    source = {"commit": "c" * 40, "sha256": "d" * 64}
    timing = folder / "paired-speed.json"
    timing.write_text(
        json.dumps(
            {
                "schema": "meiji_contiguous_control_speed_v1",
                "condition": condition,
                "manifest_sha256": "a" * 64,
                "environment": {
                    "execution_head": compare.EXECUTION_HEAD,
                    "execution_tracked_changes": False,
                },
                "assets": {
                    "adapter_commit": source["commit"],
                    "adapter_sha256": source["sha256"],
                    "batch_size": 1,
                },
                "short": {
                    "steady": {
                        "ordered_ids_sha256": "b" * 64,
                        "summary": {"stage_wall": clock},
                    },
                    "samples": [None] * 390,
                    "nvml_sampled_peak_delta_bytes": 12345,
                    "torch_peak_reserved_bytes": 123,
                },
            }
        )
    )
    log = folder / "command.log"
    log.write_text("completed")
    selection = {
        "status": "ok",
        "condition": condition,
        "job_id": "paired",
        "attempt": str(folder.relative_to(root)),
        "stage_wall": clock,
        "receipt": _pin(root, timing),
        "load": {"status": "contended", "reasons": ["external_cpu_sustained"]},
    }
    (folder / "attempt.json").write_text(
        json.dumps(
            {
                **selection,
                "log": str(log.relative_to(root)),
                "cpu_samples": [{"external_cpu_cores": 2.0}],
            }
        )
    )
    (root / "suite.json").write_text(
        json.dumps(
            {
                "schema": tools.paired_speed.SCHEMA,
                "plan": {
                    "conditions": [condition],
                    "execution_head": compare.EXECUTION_HEAD,
                    "manifest_sha256": "a" * 64,
                    "steady_ids_sha256": "b" * 64,
                    "load_policy": {},
                    "trt16": {},
                    "codino": source,
                },
                "conditions": {condition: selection},
            }
        )
    )
    monkeypatch.setattr(compare, "_queue_job", lambda *args: {"state": "done"})
    alias = tmp_path / "worktree-outputs"
    alias.symlink_to(root, target_is_directory=True)
    report = compare._paired(
        alias,
        tmp_path / "queue",
        "paired.job",
        [
            {
                "condition": condition,
                "stream": "detection",
                "score_policy": "score_ge_0_50",
                "overall_recall_0_50": 0.95,
                "overall_recall_0_75": 0.44,
                "small_recall_0_50": 0.83,
            }
        ],
    )
    assert report["status"] == "no_eligible_pairs"
    assert report["conditions"] == {} and report["joint_frontier"] == []
    assert report["excluded"] == {condition: "contended"}
    assert report["measurements"][condition]["ms_per_frame"] == 615.0
    assert report["measurements"][condition]["nvml_sampled_peak_delta_bytes"] == 12345
