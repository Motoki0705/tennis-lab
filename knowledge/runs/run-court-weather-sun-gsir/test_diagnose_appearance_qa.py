"""CPU checks for the S1 stage comparison and exploratory ratio."""

import numpy as np
from diagnose_appearance_qa import outcome, relighting_gain


def test_first_missing_is_preserved_when_a_later_control_recovers() -> None:
    matched = {"vendor_xy": [5, 7]}
    missing = {"vendor_xy": None}

    assert outcome({"sh": missing, "pbr": matched, "relit": missing}) == "sh"
    assert outcome({"sh": matched, "pbr": missing, "relit": matched}) == "pbr"
    assert outcome({"sh": matched, "pbr": matched, "relit": matched}) is None


def test_display_ratio_is_identity_off_coverage_and_matches_reinhard_on_coverage() -> None:
    reference = np.full((9, 9, 3), 0.25, dtype=np.float32)
    relit = np.full_like(reference, 1)
    covered = np.ones(reference.shape[:2], dtype=bool)
    covered[0, 0] = False
    gain = relighting_gain(relit, reference, covered, exposure=2)
    expected = (2 / 3 + 0.02) / (0.5 / 1.5 + 0.02)

    np.testing.assert_allclose(gain[covered], expected, rtol=1e-6)
    assert gain[0, 0] == 1
    np.testing.assert_array_equal(relighting_gain(reference, reference, covered, exposure=2), 1)
