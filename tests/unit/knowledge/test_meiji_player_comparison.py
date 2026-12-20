"""Comparison boundaries for fixed timing reports and representative overlays."""

from __future__ import annotations

import json
import runpy
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from numpy.typing import NDArray

from src.submodules.models.dino.person_detector import PersonDetectionResult
from src.submodules.models.vitpose.pose2d import Pose2DResult
from src.utils.inference_benchmark import BenchmarkProtocol
from src.utils.inference_benchmark_inputs import TimingSchedule
from tests.support.meiji_comparison import _timing_report

RUN = (
    Path(__file__).resolve().parents[3]
    / "knowledge/runs/run-meiji-player-model-comparison"
)


def test_frontier_keeps_equal_points_and_excludes_unqualified_conditions(
    tmp_path: Path,
) -> None:
    compare = runpy.run_path(str(RUN / "compare_conditions.py"))

    def row(model, latency, quality, *, status="measured", speed="ok", pose=False):
        return {
            "model_id": model,
            "backend": "pt16",
            "accuracy_batch_size": 1,
            "stage_p50_ms": latency,
            "workload": "detection_and_pose" if pose else "detection",
            "coverage_oks" if pose else "recall_50": quality,
            "accuracy_status": status,
            "speed_status": speed,
        }

    rows = [
        row("fast", 10, 0.90),
        row("slower-same-recall", 11, 0.90),
        row("same-speed-lower-recall", 10, 0.86),
        row("dino", 20, 0.98),
        row("equal-to-dino", 20, 0.98),
        row("failed", 1, 1, status="parity_failed"),
        row("historical", 1, 1, speed="historical"),
        row("no-speed", 1, 1, speed="pending"),
        row("unmatched", None, 1, speed="unmatched_host"),
        {**row("trt-diagnostic", 1, 1), "pareto_exclusion_reason": "Unstable plan"},
        row("joint-fast", 2, 0.80, pose=True),
        row("joint-accurate", 12, 0.92, pose=True),
    ]
    pareto = compare["frontiers"](rows)
    assert pareto == {
        "detection": ["fast/pt16", "dino/pt16", "equal-to-dino/pt16"],
        "detection_and_pose": ["joint-fast/pt16", "joint-accurate/pt16"],
    }
    compare["plot_pareto"](tmp_path, {"rows": rows, "pareto": pareto})
    assert {path.name for path in tmp_path.glob("*.png")} == {
        "pareto-detection.png",
        "pareto-detection_and_pose.png",
    }


@pytest.mark.parametrize(
    "outcome",
    [
        "ok",
        "no_order_digest",
        "wrong_order",
        "wrong_order_digest",
        "legacy",
        "infeasible_without_log",
        "implicit_parity",
        "unmatched_threads",
        "baseline_opencv_pin",
        "fp32_attention",
        "wrong_attention_identity",
    ],
)
def test_timing_uses_the_pinned_frame_order_and_wall_boundary(outcome: str) -> None:
    summarize = runpy.run_path(str(RUN / "compare_conditions.py"))["summarize_timing"]
    pin, timing_pin = "a" * 64, "b" * 64
    schedule = TimingSchedule(
        BenchmarkProtocol(batch_sizes=(1, 2)),
        (("clip_003/cam0/074",), ("clip_013/cam2/162",), ("clip_028/cam3/736",)),
        "c" * 64,
    )
    report = _timing_report(schedule, pin, timing_pin)
    settings = report["case"]["settings"]
    row = {"model_id": "dino-swin-l", "backend": "pt16"}
    opencv_pin = None
    if outcome == "wrong_order":
        report["samples"][0], report["samples"][1] = (
            report["samples"][1],
            report["samples"][0],
        )
    if outcome == "no_order_digest":
        del settings["timed_input_ids_sha256"]
    if outcome == "wrong_order_digest":
        settings["timed_input_ids_sha256"] = "d" * 64
    if outcome == "legacy":
        report["schema_version"] = 2
    if outcome == "implicit_parity":
        report["parity_not_evaluated_reason"] = None
    if outcome == "infeasible_without_log":
        report.update(
            status="infeasible",
            summary=None,
            failure={"message": "Unsupported operator"},
        )
    if outcome == "unmatched_threads":
        settings["host_threads"] = 2
    if outcome == "baseline_opencv_pin":
        del settings["opencv_threads"]
        opencv_pin = 1
    if outcome in {"fp32_attention", "wrong_attention_identity"}:
        row = {"model_id": "ecdet-l-coco", "backend": "trt16-fp32attn"}
        report["case"].update(name="ecdet-l-coco/trt16-fp32attn", backend="TRT16")
        settings["engine_condition"] = (
            "trt16" if outcome == "wrong_attention_identity" else "trt16-fp32attn"
        )

    errors = {
        "wrong_order": "sample order differs",
        "wrong_order_digest": "Timing protocol or identity mismatch",
        "legacy": "Timing protocol or identity mismatch",
        "implicit_parity": "explicit PT32 parity exclusion",
        "infeasible_without_log": "pinned terminal failure evidence",
        "unmatched_threads": "host thread settings differ",
        "wrong_attention_identity": "Timing protocol or identity mismatch",
    }
    if outcome in errors:
        with pytest.raises(ValueError, match=errors[outcome]):
            summarize(report, row, pin, timing_pin, schedule)
        return
    result = summarize(
        report, row, pin, timing_pin, schedule, verified_opencv_threads=opencv_pin
    )
    assert result["parity_status"] == "PT32未計測"
    assert result["speed_status"] == "ok"
    assert (
        result["stage_p50_ms"],
        result["model_p50_ms"],
        result["images_per_s"],
        result["nvml_peak_delta_mib"],
        result["torch_peak_allocated_mib"],
    ) == (12, 8, 75, 2, 1)
    assert (
        result["speed_batch_size"],
        result["host_threads"],
        result["opencv_threads"],
    ) == (1, 4, 1)


@pytest.mark.parametrize(
    ("backend", "expected_iou", "expected_status"),
    [("pt16", 0.9963, "passed"), ("trt16", 0.9620, "failed")],
)
def test_rfdetr_saved_pt32_comparison_preserves_measured_frontier_point(
    backend: str,
    expected_iou: float,
    expected_status: str,
) -> None:
    comparison = runpy.run_path(str(RUN / "compare_conditions.py"))
    saved = json.loads(
        (RUN.parent / "run-meiji-rfdetr-large-accuracy/results.json").read_bytes()
    )
    reference = saved["conditions"]["pt32"]["artifacts"]
    candidate = saved["conditions"][backend]["artifacts"]
    case = {"model_id": "rfdetr-l", "backend": backend, **candidate}
    cohort = {
        "id": saved["benchmark_id"],
        "sha256": saved["manifest_sha256"],
        "images": 6844,
    }
    plan = {
        "sha256": "4e3ae2a8206caa607565a8fe5726509201a11c9f11b3134b13c7aa2ae3c40e35"
    }
    timing = {
        "weights": {"model": saved["weights"]},
        "engines": {"plan": plan} if backend == "trt16" else {},
    }
    fields = comparison["rfdetr_saved_parity"](saved, case, reference, timing, cohort)
    row = {
        **case,
        **fields,
        "workload": "detection",
        "accuracy_status": "measured",
        "speed_status": "ok",
        "parity_status": "PT32未計測",
        "stage_p50_ms": 26.43,
        "recall_50": 0.9681,
    }
    assert row["historical_parity_status"] == "historical_passed"
    assert row["common_parity_status"] == expected_status
    assert row["common_parity_iou_p05"] == pytest.approx(expected_iou, abs=0.00005)
    assert row["parity_status"] == "PT32未計測"
    assert comparison["frontiers"]([row])["detection"] == [f"rfdetr-l/{backend}"]
    if backend == "trt16":
        assert "IoU P05 0.9620 < 0.98" in comparison["saved_pt32_note"](row)
        different = {**timing, "engines": {"plan": {"sha256": "0" * 64}}}
        with pytest.raises(
            ValueError,
            match="Saved RF-DETR PT32 comparison disagrees with accuracy or timing",
        ):
            comparison["rfdetr_saved_parity"](saved, case, reference, different, cohort)


@pytest.mark.parametrize(
    ("reported_commit", "verified_commit", "accepted"),
    [(None, "pinned", True), (None, None, False), ("different", "pinned", False)],
)
def test_accuracy_requires_the_pinned_scorer(
    reported_commit, verified_commit, accepted
) -> None:
    summarize = runpy.run_path(str(RUN / "compare_conditions.py"))["summarize_accuracy"]
    detection = {
        "references": 10,
        "recall_by_iou": {"0.50": 0.9, "0.75": 0.7},
        "recall_by_min_score": {"0.5": {"0.50": 0.8}},
    }
    case = {"model_id": "rtdetrv4-l", "backend": "pt16", "workload": "detection"}
    cohort = {
        "id": "fixed",
        "sha256": "digest",
        "images": 5,
        "eligible_boxes": 10,
        "scorer_commit": "pinned",
    }
    report = {
        "condition": {
            "model_id": "rtdetrv4-l",
            "backend": "pt16",
            "has_pose": False,
            "benchmark_id": "fixed",
            "manifest_sha256": "digest",
        },
        "score": {
            "images": 5,
            "overall": {
                "detection": detection,
                "pose": {"with_detection_coverage": {}},
            },
            "by_size": {"small": {"detection": {"recall_by_iou": {"0.50": 0.6}}}},
        },
    }
    if reported_commit is not None:
        report["scorer_commit"] = reported_commit
    if accepted:
        assert (
            summarize(report, case, cohort, verified_scorer_commit=verified_commit)[
                "recall_50"
            ]
            == 0.9
        )
    else:
        with pytest.raises(ValueError, match="frozen scorer or cohort"):
            summarize(report, case, cohort, verified_scorer_commit=verified_commit)


def test_panel_keeps_source_pixels_and_does_not_draw_invalid_joints(
    monkeypatch,
) -> None:
    monkeypatch.syspath_prepend(str(RUN))
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    draw = runpy.run_path(str(RUN / "render_comparison.py"))["draw_panel"]
    image: NDArray[np.uint8] = np.zeros((100, 200, 3), np.uint8)
    xy: NDArray[np.float32] = np.zeros((1, 17, 2), np.float32)
    xy[0, 0], xy[0, 1] = [48, 40], [160, 70]
    valid: NDArray[np.bool_] = np.zeros((1, 17), bool)
    valid[0, 0] = True
    panel = draw(image, "An image", np.array([[22, 20, 78, 64]]), xy, valid)
    assert panel.shape == (84, 100, 3)
    assert panel[34 + 20, 24, 1] > 100
    assert panel[34 + 35, 80].tolist() == [0, 0, 0]
    assert panel[34 + 10, 11, 1] > 100
    assert image.sum() == 0


def test_baseline_crops_only_detected_people_in_source_order(monkeypatch) -> None:
    monkeypatch.syspath_prepend(str(RUN))
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    infer_frame = runpy.run_path(str(RUN / "baseline_pytorch.py"))["infer_frame"]
    image: NDArray[np.uint8] = np.full((40, 60, 3), 16, np.uint8)
    boxes = np.array([[3, 7, 13, 27], [20, 2, 50, 12]], np.float32)
    scores = np.array([0.81, 0.65], np.float32)
    poses = torch.zeros(2, 17, 3)
    poses[:, 0] = torch.tensor([[9.0, 15.0, 1.4], [33.0, 6.0, 0.6]])
    poses[0, 1] = torch.tensor([8.0, 8.0, -0.1])

    class Detector:
        def predict(self, request):
            assert request.frame_bgr is image
            return PersonDetectionResult(boxes, scores)

    class Pose:
        def predict(self, request):
            (frame,) = request.frames_bgr
            assert frame[0] == 142 and frame[1] is image
            assert request.frame_indices.tolist() == [142, 142]
            torch.testing.assert_close(
                request.bbx_xys, torch.tensor([[8.0, 17.0, 24.0], [35.0, 7.0, 36.0]])
            )
            return Pose2DResult(poses)

    row = infer_frame(142, image, Detector(), Pose())
    np.testing.assert_array_equal(row.boxes_xyxy, boxes)
    np.testing.assert_array_equal(row.scores, scores)
    assert row.keypoints_xyc is not None
    np.testing.assert_array_equal(row.keypoints_xyc[:, 0], poses[:, 0])
    assert row.keypoints_xyc[0, 1].tolist() == [0.0, 0.0, 0.0]

    boxes, scores = boxes[:0], scores[:0]
    row = infer_frame(142, image, Detector(), Pose())
    assert row.boxes_xyxy.shape == (0, 4)
    assert row.keypoints_xyc is not None and row.keypoints_xyc.shape == (0, 17, 3)
