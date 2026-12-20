"""Stored Auto point evaluation: rebuilt outcomes, serve matching and components."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

import pytest

from src.tennis_scene.analytics.point_outcome.auto_point import stored_outcome
from src.tennis_scene.analytics.point_outcome.rules import PointOutcome, ServeAttempt
from src.tennis_scene.analytics.point_outcome.stored import (
    match_serves,
)
from tests.support.tennis_scene.analytics.point_outcome.stored_inputs import (
    reference as reference,
)


@pytest.mark.parametrize(
    ("reference", "predicted", "pairs"),
    [
        # Each reference serve takes its nearest unused detection.
        ([10, 20], [11, 19, 60], {0: 0, 1: 1}),
        ([10], [15], {0: 0}),
        ([10], [16], {}),
        # A detection between two serves goes to the closer one only.
        ([10, 14], [13], {1: 0}),
    ],
)
def test_serves_pair_one_to_one_nearest_first_within_the_window(
    reference: list[int], predicted: list[int], pairs: dict[int, int]
) -> None:
    assert match_serves(reference, predicted, 5) == pairs


def _prediction(outcome: PointOutcome, **changes: Any) -> dict[str, Any]:
    evidence = asdict(outcome)
    columns = {
        name: evidence.pop(name)
        for name in ("terminal_cause", "winner_side", "terminal_frame", "terminal_time_s")
    }
    return {
        "id": 7,
        "input_mode": "auto_events",
        **columns,
        "evidence_json": {**evidence, "input_events": [], "retry_candidates": []},
        **changes,
    }


def test_stored_outcome_rebuilds_the_rule_outcome_and_rejects_partial_rows() -> None:
    outcome = PointOutcome(
        terminal_cause="double_fault",
        server_side=1,
        winner_side=-1,
        terminal_frame=40,
        terminal_time_s=40 / 30,
        evidence_event_ids=("rule:10:shot", "rule:30:shot"),
        serve_attempts=(
            ServeAttempt(1, 0, "fault", "net", "rule:10:shot", "rule:14:net"),
            ServeAttempt(2, 0, "fault", "long", "rule:30:shot", None, None, 38),
        ),
        confidence="high",
    )
    assert stored_outcome(_prediction(outcome)) == outcome
    row = _prediction(outcome)
    del row["evidence_json"]["hold_reason"]
    for broken in (row, _prediction(outcome, input_mode="annotation_oracle")):
        with pytest.raises(ValueError, match="one automatic rule outcome"):
            stored_outcome(broken)
