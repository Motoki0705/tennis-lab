import importlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.tennis_scene.evaluation.player_pose.scoring import FrameKey, Predictions
from src.utils.checksum import dual_sha256

RUN = (
    Path(__file__).resolve().parents[5]
    / "knowledge/runs/run-meiji-temporal-detr-detection"
)


@pytest.fixture
def tools(monkeypatch):
    monkeypatch.syspath_prepend(str(RUN))
    return SimpleNamespace(
        **{
            name: importlib.import_module(name)
            for name in (
                "baseline_inputs",
                "codino_speed",
                "compare_pt16",
                "paired_speed",
                "pareto",
                "protocol",
                "render_overlay",
                "sequence_contract",
            )
        }
    )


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


def test_load_excludes_model_descendants_and_requires_sustained_external_cpu(tools):
    measure = tools.paired_speed
    stat = measure.ProcessTime
    before = {
        1: stat(1, 0, 0, 500, "coordinator"),
        2: stat(2, 1, 1, 10, "inference"),
        3: stat(3, 2, 2, 10, "inference-child"),
        4: stat(4, 0, 3, 200, "pytest"),
        5: stat(5, 0, 4, 10, "previous-pid-user"),
    }
    after = {
        1: stat(1, 0, 0, 700, "coordinator"),
        2: stat(2, 1, 1, 410, "inference"),
        3: stat(3, 2, 2, 530, "inference-child"),
        4: stat(4, 0, 3, 450, "pytest"),
        5: stat(5, 0, 6, 1400, "new-pid-user"),
    }
    sample = measure.external_cpu(
        before, after, observer_pid=1, seconds=2, ticks_per_sec=100
    )
    assert sample["external_cpu_cores"] == 1.25
    assert sample["external_top"] == [
        {"pid": 4, "command": "pytest", "cpu_cores": 1.25}
    ]
    edge = {"gpu_compute_processes": {"available": True, "processes": []}}
    short = {"external_cpu_cores": 0.4}
    assert measure.assess_load([sample, short, sample], edge, edge)["status"] == "clean"
    assert measure.assess_load([short, sample, sample], edge, edge)["reasons"] == [
        "external_cpu_sustained",
    ]
    unknown = {"gpu_compute_processes": {"available": False, "processes": []}}
    assert measure.assess_load([short, short], edge, unknown)["status"] == "unobserved"


def test_load_retry_runs_once_and_retains_second_attempt(tools):
    first = {"status": "ok", "load": {"status": "contended"}, "attempt": "01"}
    second = {"status": "ok", "load": {"status": "contended"}, "attempt": "02"}
    attempts = iter((first, second))
    assert tools.paired_speed.select_attempt(lambda: next(attempts)) == {
        **second,
        "replaces_attempt": "01",
    }


def test_paired_codino_uses_two_isolated_pt16_cases_with_pinned_source(
    tools, tmp_path, monkeypatch
):
    runner, codino = tools.paired_speed, tools.codino_speed
    root = tmp_path / "codino-assets"
    root.mkdir()
    manifest = tmp_path / "speed-manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "blocks": [
                    {
                        "clip_id": f"clip-{block}",
                        "camera_id": "cam0",
                        "start": 0,
                        "stop_exclusive": 130,
                        "warmup_frames": 30,
                    }
                    for block in range(3)
                ],
                "measured_before_warmup_filter": 390,
            }
        )
    )
    checks = []
    monkeypatch.setattr(runner, "pinned_source", lambda: checks.append("source"))
    monkeypatch.setattr(runner, "verify_ops", checks.append)
    args = SimpleNamespace(
        manifest=manifest,
        codino_assets=root,
        trt16=[],
        cohort=tmp_path / "cohort",
        source=tmp_path / "source",
        artifacts=tmp_path / "control-artifacts",
        assets=tmp_path / "temporal-assets",
        temporal_python=tmp_path / "python",
    )
    plan = runner._plan(args)
    assert checks == ["source", root]
    assert len(plan["conditions"]) == 12
    assert not set(runner.OPTIONAL_TRT).intersection(plan["conditions"])
    assert plan["codino"]["commit"] == "829cda0d08fde4b5347a26e28a565d8f7c31266a"

    for condition in codino.CONDITIONS:
        destination = tmp_path / condition
        command, receipt = runner._command(condition, plan, destination)
        assert command[0] == plan["control_python"]
        assert Path(command[3]).name == "codino_speed.py"
        assert command[command.index("--model") + 1] == condition.removesuffix("/pt16")
        assert command[command.index("--codino-assets") + 1] == str(root)
        assert command[command.index("--manifest") + 1] == str(manifest)
        assert receipt == destination / "paired-speed.json"
        environment = runner._case_environment(condition, plan)
        assert environment["PYTHONPATH"].split(os.pathsep)[1:4] == [
            str(root / name) for name in ("Co-DETR", "mmcv-v1.5.0", "python-deps")
        ]
        assert [
            environment[key]
            for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
        ] == ["4", "4", "1"]
    assert (
        "Co-DETR"
        not in runner._case_environment("taq-pt16-stride1", plan)["PYTHONPATH"]
    )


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


def test_pareto_keeps_tradeoffs_and_ties(tools):
    def row(speed: float, recall: float, small: float) -> dict[str, float]:
        return {"ms_per_frame": speed, "recall": recall, "small": small}

    values = {
        "fast": row(10, 0.8, 0.4),
        "fast-tie": row(10, 0.8, 0.4),
        "slow": row(12, 0.9, 0.3),
        "dominated": row(12, 0.8, 0.3),
        "small": row(15, 0.6, 0.5),
    }
    pareto = tools.pareto.frontier
    assert pareto(values, ("recall",)) == ["fast", "fast-tie", "slow"]
    assert pareto(values, ("small",)) == ["fast", "fast-tie", "small"]
    assert pareto(values, ("recall", "small")) == ["fast", "fast-tie", "slow", "small"]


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


def test_overlay_keeps_unscored_control_empty_and_marks_track_origins(tools):
    contract = tools.sequence_contract
    box = np.array([[2, 3, 8, 10], [5, 6, 11, 12], [10, 12, 16, 18]], np.float32)
    step = contract.StepOutput(
        282,
        282,
        contract.RawRows(
            box[:2], np.array([0.51, 0.49], np.float32), np.array([0, 1], np.uint8)
        ),
        contract.TrackRows(
            box,
            np.array([0.7, 0.7, 0.7], np.float32),
            np.array([8, 4, 9], np.int64),
            np.array([0, 1, 2], np.uint8),
            np.array([0, -1, -1], np.int64),
        ),
    )
    views = tools.render_overlay.panels(
        [],
        scoring_frame=False,
        control_name="control",
        control=None,
        score=0.50,
        temporal_name="candidate",
        output=step,
        series=("clip", "cam3"),
    )
    assert "unscored" in views[0].note and not views[1].marks
    assert len(views[2].marks) == 1 and views[2].marks[0].xyxy == (2, 3, 8, 10)
    assert [(mark.label, mark.dashed) for mark in views[3].marks] == [
        ("ID 8 decoder", False),
        ("ID 4 held/predicted", True),
        ("ID 9 unknown", True),
    ]
