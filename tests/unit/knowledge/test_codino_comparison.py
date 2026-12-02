"""CPU checks for the Co-DINO diagnostic comparison and example selection."""

from __future__ import annotations

import json
import runpy
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from src.tennis_scene.evaluation.player_pose.scoring import FrameKey, Predictions

RUN = (
    Path(__file__).resolve().parents[3]
    / "knowledge/runs/run-meiji-codetr-dinov3-detection"
)
comparison = SimpleNamespace(**runpy.run_path(str(RUN / "compare.py")))
overlays = SimpleNamespace(**runpy.run_path(str(RUN / "comparison_overlays.py")))


def test_retained_temporal_counts_use_json_integer_values(tmp_path):
    path = tmp_path / "evidence.json"
    comparison._write_json(path, {"censored": np.int64(2), "recovery": None})
    assert json.loads(path.read_bytes()) == {"censored": 2, "recovery": None}


def test_pareto_excludes_trt_without_current_passing_parity():
    point = dict(
        accuracy_status="measured",
        speed_status="ok",
        stage_p50_ms=50.0,
        recall_50=0.9,
        recall_75=0.5,
        historical_parity_status="historical_passed",
    )
    failed = dict(point, backend="trt16", parity="failed")
    skipped = dict(point, backend="trt16", parity="not_run")
    passed = dict(point, backend="trt16", parity="passed")
    diagnostic = dict(passed, measurement_status="parity_failed_diagnostic")
    failed_pt16 = dict(point, backend="pt16", parity="failed")
    assert comparison.pareto_points(
        [failed, skipped, passed, diagnostic, failed_pt16]
    ) == [
        passed,
        failed_pt16,
    ]


def test_full_cohort_parity_uses_pt16_and_applies_inclusive_cutoff_to_both_sides():
    key = FrameKey("clip", "cam0", 2)
    expected = Predictions(
        np.array([[0, 0, 4, 4], [10, 10, 12, 12]]), np.array([0.5, 0.4])
    )
    observed = Predictions(
        np.array([[0, 0, 4, 4], [20, 20, 22, 22]]), np.array([0.5, 0.4])
    )
    result = comparison.full_cohort_parity({key: expected}, {key: observed})

    all_rows = result["published_rows"]
    assert all_rows["criteria"]["reference"] == "same model PT16"
    assert not all_rows["passed"]
    assert all_rows["metrics"]["missing"] == all_rows["metrics"]["extra"] == 1
    common = result["score_ge_0_50"]
    assert common["passed"]
    assert (
        common["metrics"]["reference_boxes"] == common["metrics"]["matched_boxes"] == 1
    )
    assert common["metrics"]["candidate_boxes"] == 1


def test_split_requires_disjoint_partial_boxes_and_no_other_player_claim():
    reference = np.array([[0, 0, 10, 10], [11, 0, 20, 10]], dtype=float)
    disjoint = np.array([[0, 0, 3, 10], [3, 0, 6, 10], [11, 0, 20, 10]], dtype=float)
    covered = np.array([False, True])
    assert comparison.split_suspicions(reference, disjoint, covered) == 1

    overlap = disjoint.copy()
    overlap[1] = [2, 0, 5, 10]
    assert comparison.split_suspicions(reference, overlap, covered) == 0
    claimed = reference.copy()
    claimed[1] = disjoint[1]
    assert comparison.split_suspicions(claimed, disjoint, covered) == 0
    assert comparison.split_suspicions(reference, disjoint, np.array([True, True])) == 0


def test_overlays_prioritize_paired_sign_and_distinct_views():
    keys = [
        FrameKey("a", "0", 1),
        FrameKey("a", "0", 2),
        FrameKey("a", "1", 1),
        FrameKey("b", "0", 1),
        FrameKey("b", "1", 1),
        FrameKey("b", "2", 1),
    ]
    reference = SimpleNamespace(
        rows_by_frame=dict(zip(keys, [None] * 6, strict=True)),
        frames={key: SimpleNamespace(player_ids=(0,)) for key in keys},
        groups={
            "overlap": np.array([False, True, False, False, True, True]),
            "likely_occlusion": np.zeros(6, dtype=bool),
            "image_edge": np.zeros(6, dtype=bool),
        },
    )
    cases = [case for case, _ in overlays.PANELS[1:]]
    observed = (
        [False, False, False, True, True, True],
        [True, True, True, False, True, False],
        [True, True, True, False, False, False],
    )
    results = {
        case: SimpleNamespace(hits=np.array(hit)[:, None])
        for case, hit in zip(cases, observed, strict=True)
    }
    assert overlays.choose_examples(reference, results) == {
        "gain": [1, 2],
        "loss": [5, 3],
    }
