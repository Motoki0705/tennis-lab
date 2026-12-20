"""Validation cohorts retain the requested domain and an explicit default."""

import numpy as np
import pytest

from src.tasks.slcs.evaluation.run_evaluation import _domains


def test_domain_prefix_and_default_are_distinct_and_overlap_is_rejected():
    videos = np.array(["match_001", "match_002", "match_001"])
    rules = [("match_001", "meiji")]
    assert _domains(videos, rules, "broadcast") == {
        "match_001": "meiji",
        "match_002": "broadcast",
    }
    with pytest.raises(ValueError, match="Overlapping"):
        _domains(videos, [*rules, ("match_", "other")], "broadcast")
