"""Known-geometry LINE refinement, hard KP exclusion and failure contracts."""

from __future__ import annotations

from dataclasses import replace
from typing import Any, cast

import cv2
import numpy as np
import pytest

from src.tasks.court_detection.geometry.hybrid_homography import (
    HybridHomographyConfig,
    estimate_hybrid_homography,
    project_candidate,
    select_keypoints,
    selected_kp_residuals,
)
from src.tasks.court_detection.geometry.line_evidence import (
    LineEvidence,
    clip_segments,
    exact_distances,
    line_residual_vector,
    line_residuals,
    segment_distances,
)
from src.utils.geometry.image_size import ResizeMapping

EDGES = np.array(
    [(0, 1), (2, 3), (0, 2), (1, 3), (4, 5), (6, 7), (8, 9), (10, 11), (12, 13)]
)
CONFIG = HybridHomographyConfig(support_method="candidate_subsets", refine_candidates=3, max_nfev=100)


def scene() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    template = np.array(
        [
            [0, 0],
            [10, 0],
            [0, 24],
            [10, 24],
            [1.25, 0],
            [1.25, 24],
            [8.75, 0],
            [8.75, 24],
            [1.25, 6.4],
            [8.75, 6.4],
            [1.25, 17.6],
            [8.75, 17.6],
            [5, 6.4],
            [5, 17.6],
        ],
        dtype=float,
    )
    matrix = np.array([[20, 2, 30], [1, 9, 25], [0.005, 0.0005, 1]])
    truth = cv2.perspectiveTransform(template[None], matrix)[0]
    probability: np.ndarray = np.zeros((320, 320), dtype=np.float32)
    for a, b in EDGES:
        cv2.line(
            probability,
            tuple(np.rint(truth[a]).astype(int)),
            tuple(np.rint(truth[b]).astype(int)),
            0.95,
            3,
        )
    return template, truth, probability


def native_scene() -> tuple[np.ndarray, np.ndarray, np.ndarray, ResizeMapping]:
    """The same court in a 1280 px image, with LINE on the checkpoint's 320 px grid.

    LINE is made by the warp that makes the model input, so image pixel ``4 * x``
    is native pixel ``x``. ``cv2.resize`` would place it 1.5 px to the right.
    """
    template, truth, _ = scene()
    truth = 4 * truth
    image: np.ndarray = np.zeros((1280, 1280), dtype=np.float32)
    for a, b in EDGES:
        start, stop = (tuple(np.rint(16 * truth[i]).astype(int)) for i in (a, b))
        cv2.line(image, start, stop, 0.95, 13, cv2.LINE_8, shift=4)
    native = cv2.warpPerspective(
        cv2.GaussianBlur(image, (0, 0), 2), np.diag([0.25, 0.25, 1.0]), (320, 320)
    )
    return template, truth, native, ResizeMapping((4.0, 4.0))


def test_native_line_agrees_with_exact_kp_in_image_pixels() -> None:
    """KP and LINE describe one court, so LINE must not pull the fit off exact KP."""
    template, truth, native, mapping = native_scene()
    result = estimate_hybrid_homography(
        template, truth, np.full(14, 0.9), native, edges=EDGES, image_size_hw=(1280, 1280),
        image_from_line=mapping, config=replace(CONFIG, max_candidates=100, refine_candidates=1),
    )
    assert result.status == "ok"
    np.testing.assert_allclose((result.projected - truth).mean(axis=0), 0, atol=0.3)


def test_distances_do_not_depend_on_the_thread_limit_or_the_memory_address() -> None:
    """A worker process has one thread, where OpenCV would take a less exact way."""
    _, _, probability = scene()
    lines = (probability > 0.5).astype(np.uint8)
    threads, ipp = cv2.getNumThreads(), cv2.ipp.useIPP()

    def at(offset: int, mask: np.ndarray) -> np.ndarray:
        memory: np.ndarray = np.empty(mask.size + 128, np.uint8)
        start = -memory.ctypes.data % 64 + offset
        moved = memory[start : start + mask.size].reshape(mask.shape)
        moved[:] = mask
        return moved

    try:
        for mask in (lines, 1 - lines):
            cv2.setNumThreads(4)
            expected = exact_distances(mask)
            cv2.setNumThreads(1)
            for offset in (0, 1, 16, 33):
                np.testing.assert_array_equal(exact_distances(at(offset, mask)), expected)
        assert cv2.ipp.useIPP() is ipp
    finally:
        cv2.setNumThreads(threads)
    # The nearest marking is a whole number of columns and rows away.
    rows, columns = np.nonzero(lines)
    nearest = np.hypot(rows - 300, columns - 10).min()
    assert exact_distances(1 - lines)[300, 10] == pytest.approx(nearest, abs=1e-4)


def test_native_line_without_its_mapping_is_rejected() -> None:
    _, _, native, mapping = native_scene()
    with pytest.raises(ValueError, match="needs its mapping"):
        LineEvidence.from_probability(native, (1280, 1280))
    assert LineEvidence.from_probability(native, (1280, 1280), image_from_line=mapping).width == 1280


@pytest.mark.parametrize("support_method", ["legacy", "candidate_subsets"])
def test_line_corrects_biased_kp_and_excludes_confident_outliers(
    monkeypatch: pytest.MonkeyPatch, support_method: str,
) -> None:
    import src.tasks.court_detection.geometry.hybrid_homography as module

    template, truth, probability = scene()
    observed = truth + [1.7, 0.9]
    bad = [0, 3, 13]
    observed[bad] += [60, -50]
    scores = np.full(14, 0.8)
    scores[bad] = 0.99
    selections = []
    original = module.selected_kp_residuals

    def capture(*args: Any, **kwargs: Any) -> Any:
        selections.append(args[3].copy())
        return original(*args, **kwargs)

    monkeypatch.setattr(module, "selected_kp_residuals", capture)
    result = estimate_hybrid_homography(
        template,
        observed,
        scores,
        probability,
        edges=EDGES,
        image_size_hw=(320, 320),
        config=replace(CONFIG, support_method=support_method),
    )
    assert result.status == "ok"
    assert 4 <= result.selected.sum() <= 8
    assert not result.selected[bad].any()
    assert (result.observation_diagnostics is None) == (support_method == "legacy")
    assert all(4 <= mask.sum() <= 8 for mask in selections)
    assert result.best is not None
    assert 1 <= len(result.seeds) <= CONFIG.refine_candidates
    assert [seed.score for seed in result.seeds] == sorted(
        seed.score for seed in result.seeds
    )
    assert result.line_selection is not None
    assert result.seeds[0] is result.line_selection
    assert result.seeds[0].score == result.line_selection.score
    assert all(
        np.sqrt(np.mean((seed.projected - previous.projected) ** 2))
        > 0.002 * np.hypot(320, 320)
        for index, seed in enumerate(result.seeds)
        for previous in result.seeds[:index]
    )
    assert tuple(np.flatnonzero(result.selected)) == result.best.selection_history[-1]
    if support_method == "candidate_subsets":
        assert result.solve_diagnostics
        winning: list[dict[str, Any]] = [solve for solve in result.solve_diagnostics if solve["stop_reason"] == "converged" and
                   np.allclose(solve["fitted_homography"], result.matrix)]
        assert len(winning) >= 1
        assert winning[0]["selected_indices"] == np.flatnonzero(result.selected).tolist()
        np.testing.assert_allclose(winning[0]["selected_residuals_px"], result.residuals_px[result.selected])
        assert len(set(result.best.selection_history)) == 1  # fixed across both distance fields
    else:
        assert not result.solve_diagnostics
    before = np.mean(np.linalg.norm(result.kp_only.projected - truth, axis=1))
    after = np.mean(np.linalg.norm(result.projected - truth, axis=1))
    assert after < 0.8
    assert after < 0.5 * before
    assert max(
        np.linalg.norm(
            result.projected[result.selected] - observed[result.selected], axis=1
        )
    ) <= CONFIG.threshold_diagonal_ratio * np.hypot(320, 320)


def test_rejected_kp_have_exactly_zero_effect_on_objective() -> None:
    _, truth, _ = scene()
    observed = truth + 0.3
    selected: np.ndarray = np.zeros(14, dtype=bool)
    selected[[0, 1, 2, 3, 8, 9]] = True
    scores = np.full(14, 0.8)
    expected = selected_kp_residuals(truth, observed, scores, selected, 3)
    observed[~selected] = np.nan
    scores[~selected] = 1e100
    actual = selected_kp_residuals(truth, observed, scores, selected, 3)
    np.testing.assert_array_equal(expected, actual)
    assert len(actual) == 2 * selected.sum()


def test_new_support_candidate_recovers_after_fixed_set_becomes_inconsistent() -> None:
    template, truth, probability = scene()
    rng = np.random.default_rng(17)
    observed = truth + rng.normal(0, 1.6, truth.shape)
    scores = rng.uniform(.6, 1., 14)
    config = HybridHomographyConfig(support_method="candidate_subsets", max_candidates=100, refine_candidates=2)
    before = estimate_hybrid_homography(template, observed, scores, probability, edges=EDGES,
        image_size_hw=(320, 320), config=replace(config, support_method="fixed_subsets"))
    assert before.matrix is None and before.status == "joint_optimization_failed"
    result = estimate_hybrid_homography(template, observed, scores, probability, edges=EDGES,
        image_size_hw=(320, 320), config=config)
    assert result.matrix is not None and result.status == "ok"
    assert np.max(np.linalg.norm(result.projected - truth, axis=1)) < 1.
    winning: dict[str, Any] = next(s for s in result.solve_diagnostics if s["stop_reason"] == "converged"
                   and np.allclose(s["fitted_homography"], result.matrix))
    assert winning["parent_candidate_id"] is not None
    parent = result.solve_diagnostics[cast(int, winning["parent_candidate_id"])]
    assert parent["stop_reason"] == "fixed_support_inconsistent"
    assert winning["selected_indices"] == np.flatnonzero(result.selected).tolist()
    np.testing.assert_allclose(winning["selected_residuals_px"], result.residuals_px[result.selected])
    assert result.best is not None and len(set(result.best.selection_history)) == 1
    identities = [(s["seed_index"], tuple(cast(list[int], s["selected_indices"]))) for s in result.solve_diagnostics]
    assert len(set(identities)) == len(identities)
    assert len(result.solve_diagnostics) <= config.refine_candidates * config.max_support_candidates


def test_nonconvergent_joint_fit_has_no_kp_only_fallback() -> None:
    template, truth, probability = scene()
    result = estimate_hybrid_homography(
        template,
        truth + [1.7, 0.9],
        np.full(14, 0.8),
        probability,
        edges=EDGES,
        image_size_hw=(320, 320),
        config=replace(CONFIG, max_nfev=1),
    )
    assert result.status == "joint_optimization_failed"
    assert result.matrix is None
    assert result.kp_only.matrix is not None
    assert result.line_selection is not None
    assert result.seeds  # Seeds survive failures after candidate generation.
    assert not result.selected.any()
    assert {s["stop_reason"] for s in result.solve_diagnostics} == {"optimizer_failed"}


def test_a_projection_pole_inside_court_is_rejected() -> None:
    template, _, _ = scene()
    matrix = np.array([[20, 2, 30], [1, 9, 25], [1, 0, -5.1]])
    assert project_candidate(matrix, template) is None


def test_gate_excludes_geometric_and_line_outliers_and_never_uses_all_points() -> None:
    template, truth, _ = scene()
    scores = np.linspace(0.99, 0.5, 14)
    observed = truth.copy()
    observed[0] += 50  # highest score does not override geometry
    distances = np.zeros(14)
    distances[1] = 30  # a plausible KP unsupported by LINE is also excluded
    selected = select_keypoints(template, observed, scores, truth, distances, 3, CONFIG)
    assert selected.sum() == 8
    assert not selected[:2].any()
    # The default original ranking is confidence-first, including stable ties.
    assert np.flatnonzero(selected).tolist() == list(range(2, 10))
    tied = select_keypoints(template, truth, np.ones(14), truth, np.zeros(14), 3, HybridHomographyConfig())
    assert np.flatnonzero(tied).tolist() == list(range(8))
    all_good = select_keypoints(
        template, truth, scores, truth, np.zeros(14), 3, replace(CONFIG, max_kp=100)
    )
    assert all_good.sum() == 13  # even a caller's high cap cannot include all KP


@pytest.mark.parametrize("value", [0.0, 1.0])
def test_absent_or_diffuse_line_is_explicit_failure(value: float) -> None:
    template, truth, probability = scene()
    result = estimate_hybrid_homography(
        template,
        truth,
        np.ones(14),
        np.full_like(probability, value),
        edges=EDGES,
        image_size_hw=(320, 320),
        config=CONFIG,
    )
    assert result.status == "insufficient_or_diffuse_line_evidence"
    assert result.seeds == ()
    assert result.matrix is None
    assert not result.selected.any()
    assert np.isnan(result.projected).all()
    assert result.kp_only.matrix is not None  # deliberately not used as fallback


def test_fewer_than_four_eligible_kp_does_not_invent_correspondences() -> None:
    template, truth, probability = scene()
    scores = np.zeros(14)
    scores[:3] = 1
    result = estimate_hybrid_homography(
        template,
        truth,
        scores,
        probability,
        edges=EDGES,
        image_size_hw=(320, 320),
        config=CONFIG,
    )
    assert result.status == "no_jointly_supported_candidate"
    assert result.seeds == ()
    assert result.matrix is None


def test_bidirectional_line_objective_penalizes_collapsed_court() -> None:
    _, truth, probability = scene()
    evidence = LineEvidence.from_probability(probability, (320, 320))
    real, real_diag = line_residuals(truth, EDGES, evidence, 3)
    collapsed = truth.mean(axis=0) + 0.15 * (truth - truth.mean(axis=0))
    wrong, wrong_diag = line_residuals(collapsed, EDGES, evidence, 3)
    assert wrong @ wrong > real @ real + 5
    assert real_diag["reverse_support"] > 0.95
    assert wrong_diag["reverse_support"] < 0.2


def test_refinement_cannot_erase_previously_visible_markings() -> None:
    _, truth, probability = scene()
    evidence = LineEvidence.from_probability(probability, (320, 320))
    _, initial = line_residuals(truth, EDGES, evidence, 3)
    moved = truth + [0, -1000]
    unconstrained, _ = line_residuals(moved, EDGES, evidence, 3)
    required = np.array(initial["visible_segment_mask"], dtype=bool)
    fixed, diagnostic = line_residuals(moved, EDGES, evidence, 3, required_visible=required)
    assert fixed @ fixed > unconstrained @ unconstrained + 15
    assert diagnostic["forward_support"] == 0
    solved = line_residual_vector(moved, EDGES, evidence, 3, samples_per_line=40,
        distance_field=evidence.distance, required_visible=required)
    np.testing.assert_array_equal(solved, fixed)


def test_segment_distances_stop_at_the_ends_of_the_segment() -> None:
    points = np.array([[-3.0, 4.0], [5.0, 3.0], [13.0, -4.0]])
    distances = segment_distances(points, np.array([[[0.0, 0.0], [10.0, 0.0]]]))
    np.testing.assert_allclose(distances, [[5.0], [3.0], [5.0]])


def test_collapsed_boundary_peaks_are_excluded_before_candidate_generation() -> None:
    template, truth, probability = scene()
    observed = truth.copy()
    bad = [1, 3, 6, 7]
    observed[bad] = [319, 180]
    result = estimate_hybrid_homography(template, observed, np.full(14, .9), probability,
        edges=EDGES, image_size_hw=(320, 320), config=replace(CONFIG, max_candidates=300, refine_candidates=2))
    assert result.status == "ok"
    assert not result.selected[bad].any()
    assert result.observation_diagnostics is not None
    assert result.observation_diagnostics["boundary_censored_indices"] == bad
    assert result.observation_diagnostics["duplicate_peak_indices"] == bad
    assert np.max(np.linalg.norm(result.projected - truth, axis=1)) < 2


def test_cropped_segments_are_clipped_without_assuming_missing_lines() -> None:
    segments = np.array(
        [
            [[-10, 5], [30, 5]],
            [[5, -10], [5, 30]],
            [[-20, 3], [-10, 3]],
            [[-20, -2], [30, -2]],
        ],
        dtype=float,
    )
    clipped, visible = clip_segments(segments, 20, 10)
    assert visible.tolist() == [True, True, False, False]
    np.testing.assert_allclose(clipped[:2], [[[0, 5], [19, 5]], [[5, 0], [5, 9]]])


@pytest.mark.parametrize("value", [np.nan, -0.1, 1.1])
def test_invalid_line_probabilities_raise(value: float) -> None:
    template, truth, probability = scene()
    probability[0, 0] = value
    with pytest.raises(ValueError, match="probabilities"):
        estimate_hybrid_homography(
            template,
            truth,
            np.ones(14),
            probability,
            edges=EDGES,
            image_size_hw=(320, 320),
            config=CONFIG,
        )
