import json
from types import SimpleNamespace

import numpy as np
import pytest

from src.tennis_scene.evaluation.player_pose.scoring import (
    ReferenceFrame,
)
from src.utils.checksum import dual_sha256
from tests.support.tennis_scene.temporal_comparison import tools as tools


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


def test_query_audit_separates_low_score_from_missing_geometry(tools):
    reference = ReferenceFrame(
        np.arange(3),
        np.array([[1, 2, 11, 12], [20, 20, 38, 30], [60, 20, 80, 40]]),
        np.zeros((3, 17, 2)),
        np.ones((3, 17), dtype=bool),
    )
    raw = {
        "boxes_xyxy": [[1, 2, 11, 12], [22, 20, 38, 30], [0, 0, 5, 5]],
        "scores": [0.50, 0.12, 0.99],
    }
    counts = tools.recall_audit.frame_counts(reference, raw, 0.8)
    assert counts["references"] == 3
    assert counts["unfiltered_0.50"] == 2
    assert counts["unfiltered_0.75"] == 2
    assert counts["references_with_localized_query"] == 2
    assert counts["references_with_only_low_score_query"] == 1
    assert counts["common_0.50"] == 1
    assert counts["official_0.50"] == 0


def test_trt16_backend_difference_uses_paired_clusters_at_each_iou(tools):
    reference = SimpleNamespace(
        times=np.arange(4),
        groups={"overall": np.ones(4, dtype=bool)},
        cluster_rows={
            ("clip1", "cam0", 0): np.array([0, 1]),
            ("clip2", "cam0", 0): np.array([2, 3]),
        },
    )
    pt16 = SimpleNamespace(hits=np.array([[1, 0], [0, 0], [1, 0], [0, 0]], dtype=bool))
    trt16 = SimpleNamespace(hits=np.array([[1, 1], [0, 0], [1, 1], [0, 0]], dtype=bool))
    result = tools.compare_trt16.paired_differences(
        reference, {"trt16": trt16}, {"pt16": pt16}, ("overall",)
    )
    overall = result["strata"]["overall"]
    assert overall["clusters"] == 2
    by_iou = overall["recall_by_iou"]
    assert by_iou["0.50"]["baseline"] == by_iou["0.75"]["baseline"] == "pt16"
    assert by_iou["0.50"]["conditions"]["trt16"] == {
        "difference_pp": 0.0,
        "interval_95_pp": [0.0, 0.0],
        "judgement": "equivalent",
    }
    assert by_iou["0.75"]["conditions"]["trt16"] == {
        "difference_pp": 50.0,
        "interval_95_pp": [50.0, 50.0],
        "judgement": "superior",
    }


def test_steady_cpu_load_checks_the_window_and_retains_legacy_decision(tools):
    runner = tools.paired_speed
    edge = {"gpu_compute_processes": {"available": True, "processes": []}}
    short = {
        "windows": [
            {
                "started_at_utc": "2026-12-02T01:00:00+00:00",
                "step_start_offsets_ms": [0.0, 4000.0, 8000.0],
                "window": {"warmup_frames": 1},
            }
        ],
        "samples": [{}, {}, {"wall_ms": 1000.0}],
    }
    intervals = [
        {
            "at_utc": f"2026-12-02T01:00:{end:02}+00:00",
            "seconds": 2,
            "external_cpu_cores": cores,
        }
        for end, cores in ((2, 8.0), (4, 8.0), (6, 1.0), (8, 3.0), (10, 9.0))
    ]
    load = runner.assess_steady_load(intervals, edge, edge, short)
    assert load["status"] == "clean"
    assert load["samples"] == 2
    assert load["median_external_cores"] == 2.0
    assert load["p95_external_cores"] == pytest.approx(2.9)
    assert load["legacy"] == {
        "status": "contended",
        "reasons": ["external_cpu_sustained"],
    }


def test_model_gpu_metrics_requires_events_for_every_steady_frame(tools):
    gpu_stats = {"items": 300, "samples": 300}
    samples = [{"stages": [{"stage": "forward", "gpu_ms": 1.25}]}] * 300
    short = {
        "windows": [{"processed_frames": 100, "window": {"warmup_frames": 0}}] * 3,
        "samples": samples,
        "steady": {"summary": {"model_gpu": gpu_stats}},
    }
    assert tools.paired_speed.model_gpu_metrics(short) == gpu_stats
    samples[299] = {"stages": [{"stage": "forward", "gpu_ms": 0.0}]}
    with pytest.raises(ValueError, match="CUDA event"):
        tools.paired_speed.model_gpu_metrics(short)


def test_speed_repeat_requires_full_scoring_at_the_same_head_and_parity(
    tools, tmp_path
):
    runner = tools.paired_speed
    job = "memotr.job"
    output = tmp_path / "accuracy"
    head = "e" * 40
    plan = {
        "execution_head": head,
        "quiet_repeat": {"accuracy_job": job, "accuracy_directory": str(output)},
        "trt16": {runner.MEMOTR_TRT: {"parity_sha256": "expected-parity"}},
    }
    with pytest.raises(ValueError, match="must complete before timing"):
        runner.completed_accuracy(plan, tmp_path)
    (tmp_path / "done").mkdir()
    (tmp_path / "done" / job).touch()
    capture = tmp_path / "repro" / "memotr"
    capture.mkdir(parents=True)
    (capture / "run.json").write_text(json.dumps({"commit": head}))
    (capture / "output_dir.txt").write_text(f"{output}\n")
    (output / "sequence").mkdir(parents=True)
    execution = {"execution_head": head, "execution_tracked_changes": False}
    evaluation = {"manifest_sha256": tools.protocol.EVALUATION_SHA256}
    sequence = {
        "provenance": {
            **execution,
            "parity_receipt_sha256": "expected-parity",
            "engine_plan_sha256": {"frame": "frame-plan", "memory": "memory-plan"},
        },
        "backend": "trt16",
        "settings": {"condition": runner.MEMOTR_TRT},
        "input": {"evaluation": evaluation, "images": 13656, "nominal_stride": 1},
        "series": [{}] * 24,
    }
    sequence_path = output / "sequence/receipt.json"
    sequence_path.write_text(json.dumps(sequence))
    score = {
        "condition": runner.MEMOTR_TRT,
        "scoring_images": 6844,
        "evaluation": evaluation,
        "sequence_receipt_sha256": dual_sha256(sequence_path),
        "scoring_execution": execution,
        "diagnostics": {
            "raw": {
                "official": {
                    "spatial": {"overall": {"detection": {"references": 26276}}}
                }
            }
        },
    }
    score_path = output / "accuracy.json"
    score_path.write_text(json.dumps(score))
    assert runner.completed_accuracy(plan, tmp_path)["accuracy_sha256"] == dual_sha256(
        score_path
    )
    score_path.write_text(json.dumps({**score, "scoring_images": 6843}))
    with pytest.raises(ValueError, match="Inconsistent"):
        runner.completed_accuracy(plan, tmp_path)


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
