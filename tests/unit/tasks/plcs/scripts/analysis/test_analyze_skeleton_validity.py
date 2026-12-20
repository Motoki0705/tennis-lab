"""Synthetic threshold-survey inputs, without datasets or checkpoints."""


import numpy as np
import pytest

from src.tasks.plcs.scripts.analysis.analyze_skeleton_validity import (
    FrequencySurvey,
)
from tests.support.tasks.plcs_skeleton import _archive_arrays


def test_frequency_counts_by_bone_plane_and_axis_exclude_padding_and_use_candidates() -> (
    None
):
    pose, padding = _archive_arrays()
    survey = FrequencySurvey([0.0, 4.0], [0.0, 0.9])
    survey.update(pose, padding, chunk_size=1)
    result = survey.result()
    assert (
        result["total_frames"],
        result["nonpadding_frames"],
        result["padding_frames"],
    ) == (3, 2, 1)
    metrics = result["metrics"]
    assert metrics["bone_length_m"][0]["invalid_count"] == [1] * 12
    assert metrics["bone_length_m"][0]["invalid_fraction"] == [0.5] * 12
    assert metrics["bone_length_m"][1]["invalid_count"] == [
        2,
        2,
        2,
        2,
        2,
        1,
        2,
        1,
        2,
        2,
        1,
        1,
    ]
    assert metrics["torsion_plane_sine"][0]["invalid_count"] == [[1, 1]] * 4
    # The left forearm plane has normalized cross magnitude 4/5, independently
    # of the raw cross magnitude 12. The larger candidate must count it.
    assert metrics["torsion_plane_sine"][1]["invalid_count"] == [
        [1, 2],
        [1, 1],
        [1, 1],
        [1, 1],
    ]
    assert metrics["torsion_plane_sine"][1]["invalid_fraction"] == [
        [0.5, 1.0],
        [0.5, 0.5],
        [0.5, 0.5],
        [0.5, 0.5],
    ]
    assert metrics["torso_axis_length_m"][0]["invalid_count"] == [1, 1, 1]
    assert metrics["torso_axis_length_m"][1]["invalid_count"] == [2, 2, 2]
    assert metrics["torso_plane_sine"][0]["invalid_count"] == [1, 1]
    assert metrics["bone_length_m"][0]["any_invalid_fraction"] == 0.5


def test_nonfinite_observation_and_all_padding_are_errors() -> None:
    pose, padding = _archive_arrays()
    survey = FrequencySurvey([0.0], [0.0])
    with pytest.raises(ValueError, match="finite"):
        survey.update(pose, np.zeros_like(padding))
    survey = FrequencySurvey([0.0], [0.0])
    survey.update(pose, np.ones_like(padding))
    with pytest.raises(ValueError, match="No valid"):
        survey.result()


@pytest.mark.parametrize("thresholds", [[], [-1.0], [float("nan")], [0.0, 0.0]])
def test_threshold_candidates_are_explicit_and_validated(
    thresholds: list[float],
) -> None:
    with pytest.raises(ValueError, match="Threshold"):
        FrequencySurvey(thresholds, [0.0])
