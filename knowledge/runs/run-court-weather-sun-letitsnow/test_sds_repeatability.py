"""CPU tests for the rerun comparison and decision rule."""

import pytest
import torch
from summarize_sds_repeatability import compare, within_rerun_spread


def test_compare_uses_the_larger_relative_error_and_measures_angle() -> None:
    a = {
        "gradient": torch.tensor([3.0, 4.0]),
        "latent": torch.tensor([4.0]),
        "report": {"label": "a"},
    }
    b = {
        "gradient": torch.tensor([0.0, 4.0]),
        "latent": torch.tensor([5.0]),
        "report": {"label": "b"},
    }
    result = compare(a, b)
    assert result["pair"] == ["a", "b"]
    assert result["latent_relative_l2"] == 0.25
    assert result["gradient_relative_l2"] == 0.75
    assert result["gradient_cosine"] == pytest.approx(0.8)
    assert result["gradient_bitwise_equal"] is False
    assert compare(a, a)["gradient_bitwise_equal"] is True


def test_both_gradient_extrema_must_be_within_the_rerun_spread() -> None:
    baseline = {"gradient_relative_l2_max": 0.2, "gradient_cosine_min": 0.9}
    assert within_rerun_spread(baseline, baseline)
    assert not within_rerun_spread({**baseline, "gradient_cosine_min": 0.89}, baseline)
    assert not within_rerun_spread(
        {**baseline, "gradient_relative_l2_max": 0.21}, baseline
    )
