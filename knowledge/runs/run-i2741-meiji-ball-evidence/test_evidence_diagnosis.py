"""Checks for fixed detector diagnostics and independent audit publication."""

from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest
from diagnose_evidence import candidate_hits, nms_audit, summarize_val
from diagnose_reference_offsets import candidate_sensitivity, temporal_residuals
from publish_audit_reference import resolve_answer
from render_audit_sheets import Image, tile_groups, tile_sheet

from src.tennis_scene.pipeline.components.ball.ball_evidence import BallHeatmapEvidence


def test_val_matching_uses_strict_source_pixels_and_gross_limits() -> None:
    frame = {
        "raw_valid": np.array([True, True, True, True, False, True, True, True]),
        "gated": np.array([True, True, True, False, False, True, True, True]),
        "accepted": np.array([True, True, True, False, False, True, True, False]),
        "raw_error": np.array([3, 4, 21, 1, 1, 20, 40, 40.01]),
        "after_error": np.array([4, 1, 20, 0, 0, 20, 40, 0]),
        "loess_shift": np.array([1, 3, 1, 0, 0, 0, 0, 0]),
        "other_before": np.array([False, True, True, False, True, False, False, False]),
        "other_after": np.array([False, True, False, False, True, False, False, False]),
        "scale": np.ones(8),
    }
    result = summarize_val(frame, np.ones(8, dtype=bool))
    assert [result[key]["hits"] for key in ("top1_before", "top1_after", "top8_before", "top8_after")] == [3, 2, 5, 4]
    assert result["raw_wrong_top8_after"] == {"hits": 1, "eligible": 5, "rate": 0.2}
    assert result["raw_wrong_no_correct_top8_after"]["hits"] == 4
    assert result["false_rejected_linear_gate"] == {"hits": 1, "eligible": 2, "rate": 0.5}
    assert result["loess_correct_to_wrong"] == {"hits": 1, "eligible": 1, "rate": 1.0}
    assert result["gross_error"]["20"]["raw"]["hits"] == 3
    assert result["gross_error"]["40"]["raw"]["hits"] == 1
    assert summarize_val(frame, np.zeros(8, dtype=bool))["top1_after"]["rate"] is None


def test_candidate_sensitivity_scales_each_strict_width_and_keeps_a_fixed_raw_wrong_cohort() -> None:
    frames = {
        "scale": np.array([1, 2, 1, 1, 1]),
        "raw_valid": np.array([True, True, True, True, False]),
        "raw_error": np.array([4, 8, 9, 20, 2]),
        "other_before": np.array([3, 7, np.inf, 19, np.inf]),
        "other_after": np.array([np.inf, 7, np.inf, np.inf, np.inf]),
    }
    result = candidate_sensitivity(frames, np.ones(5, dtype=bool))
    metrics = ("top1_before", "top8_before", "top1_after", "top8_after", "no_correct_top8_after")
    assert [tuple(rates[name]["hits"] for name in metrics) for rates in result.values()] == [
        (1, 3, 0, 1, 4), (4, 4, 3, 3, 2), (4, 5, 3, 3, 2),
    ]
    assert result["4"]["raw_wrong_top8_before"] == {"hits": 2, "eligible": 4, "rate": 0.5}
    assert result["4"]["raw_wrong_top8_after"] == {"hits": 1, "eligible": 4, "rate": 0.25}
    assert result["20"]["raw_wrong_top8_before"] == {"hits": 1, "eligible": 1, "rate": 1.0}
    assert result["20"]["raw_wrong_top8_after"] == {"hits": 0, "eligible": 1, "rate": 0.0}


def test_temporal_residuals_use_contiguous_pairs_and_omit_unobserved_shift_targets() -> None:
    detection = np.array([[0, 0], [1, 4], [3, 8], [7, 12], [13, 16], [21, 20], [31, 24]])
    reference = detection.copy()
    reference[2] = [4, 10]
    result = temporal_residuals(
        reference, detection,
        np.array([True, True, True, True, True, False, True]),
        np.array([False, True, True, True, True, True, True]),
    )
    np.testing.assert_array_equal(result["residual"], [[1, 2], [0, 0]])
    np.testing.assert_array_equal(result["velocity"], [[3, 4], [5, 4]])
    shifts = ("-2", "-1", "-0.5", "0", "+0.5", "+1", "+2")
    observed = [result[lag][0] for lag in shifts]
    np.testing.assert_allclose(observed, np.sqrt([np.nan, 45, 20, 5, 1, 13, 117]))


def test_nms_tied_max_preserves_distinct_cell_and_window_origin() -> None:
    evidence = cast(BallHeatmapEvidence, SimpleNamespace(
        candidate_valid=np.array([[True], [False], [True]]),
        candidate_cells=np.array([[[4, 1]], [[0, 0]], [[2, 3]]]),
        candidate_scores=np.array([[0.9], [0.0], [0.8]]),
        candidate_uv_px=np.array([[[40, 10]], [[0, 0]], [[20.0002, 30]]]),
        selected_window_start=np.array([0, 0, 1]), selected_time_index=np.array([1, 2, 2]),
    ))
    counts, maximum, rows = nms_audit(evidence, np.array([[10, 20], [50, 10], [20, 30]]),
                                    np.array([0.9, 0.4, 0.8]), np.array([[1, 2], [5, 1], [2, 3]]))
    assert counts["different_cell_equal_max_score"] == counts["no_valid_nms"] == 1
    assert counts["same_native_cell_score_uv_exactly"] == 0
    assert counts["same_native_cell_score_uv_within_rounding"] == 1
    assert maximum == pytest.approx(0.0002)
    assert (rows[0]["frame"], rows[0]["window_time_index"], rows[0]["nms_cell"]) == (1, 2, None)
    np.testing.assert_array_equal(rows[1]["nms_cell"], [4, 1])


def test_candidate_cap_reserves_slot_zero_for_raw_even_if_nms_misses_it() -> None:
    cells = np.stack((np.arange(8), np.zeros(8, dtype=int)), axis=-1)[None]
    evidence = cast(BallHeatmapEvidence, SimpleNamespace(
        candidate_cells=cells, candidate_uv_px=cells * 10, candidate_valid=np.ones((1, 8), bool),
        candidate_scores=np.array([[0.9, 0.8, 0.8, 0.7, 0.6, 0.5, 0.4, 0.2]]), heatmaps=np.zeros((1, 3, 9)),
    ))
    before, after = candidate_hits(np.array([[70, 0]]), np.array([[8, 0]]), evidence)
    assert not before[0] and not after[0]
    before, after = candidate_hits(np.array([[70, 0]]), np.array([[0, 0]]), evidence)
    assert before[0] and not after[0]


def test_tile_has_native_margin_and_uses_each_temporal_offset() -> None:
    marks = [{"label": "A", "xy_px": [0.5, 1.25]}, {"label": "B", "xy_px": [120, 130]},
             {"label": "C", "xy_px": [1900, 1040]}]
    assert [item[0] for item in tile_groups(marks, (1920, 1080))] == [(0, 0, 169, 179), (1852, 992, 1920, 1080)]
    frames: dict[int, Image] = {offset: np.full((70, 95, 3), (offset + 3) * 30, dtype=np.uint8) for offset in (-1, 0, 1, 2)}
    sheet = tile_sheet(frames, (5, 7, 80, 60), [{"label": "A", "xy_px": [32, 30]}])
    assert sheet.shape == (260, 450, 3)
    assert sheet[34, 10, 0] == 28  # Missing t=-2 receives the empty canvas.
    assert sheet[34, 160, 0] == 60
    assert sheet[34, 310, 0] == 90
    assert sheet[164, 10, 0] == 120
    assert sheet[164, 160, 0] == 150


def test_review_resolves_marks_and_keeps_nonvisible_states_distinct() -> None:
    decision = {"case_id": "opaque", "answer": "G", "reason": "Bright object moves in the clean frames."}
    marks = [{"label": "G", "xy_px": [19.75, 31.25]}]
    assert resolve_answer(decision, marks, (1920, 1080)) == ("visible", [19.75, 31.25])
    for state in ("occluded", "out_of_frame", "unknown"):
        assert resolve_answer({**decision, "answer": state}, marks, (1920, 1080)) == (state, None)
    with pytest.raises(ValueError, match="inside the native frame"):
        resolve_answer({**decision, "answer": "coordinate", "center_px": [1920.0, 80]}, marks, (1920, 1080))
