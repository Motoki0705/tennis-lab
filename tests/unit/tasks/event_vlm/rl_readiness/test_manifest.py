import pytest

from src.tasks.event_vlm.rl_readiness.manifest import stratified_quarter


def test_quarter_floors_per_stratum_and_preserves_pilot_and_hash_order() -> None:
    strata = {
        **dict.fromkeys(map(str, range(11)), "large"),
        **dict.fromkeys("abcde", "small"),
        **dict.fromkeys("wxyz", "other"),
    }
    # 11 -> 2, 5 -> 1 (two pilot IDs win), 4 -> 1. Among 1..10 the first
    # SHA-256 for seed 4854 is 8 (01a4dd6c...), followed by 6 (1893aa75...).
    pilot = ["b", "0", "d", "z"]
    expected = ["0", "8", "b", "d", "z"]
    assert stratified_quarter(strata, pilot) == expected
    assert stratified_quarter(dict(reversed(strata.items())), pilot[::-1]) == expected


@pytest.mark.parametrize("pilot", [["q", "q"], ["unknown"]])
def test_quarter_rejects_invalid_pilot_membership(pilot: list[str]) -> None:
    with pytest.raises(ValueError, match="distinct pilot IDs"):
        stratified_quarter({"q": "only"}, pilot)
