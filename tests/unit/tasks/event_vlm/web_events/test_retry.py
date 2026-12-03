"""Classify transient runner failures before initiating a second paid turn."""

import pytest

from src.tasks.event_vlm.web_events.retry import transient_failure


@pytest.mark.parametrize(
    ("reason", "message", "expected"),
    [
        ("usage_limit", "429 rate limit reached", True),
        ("runtime_error", "HTTP 503 Service Unavailable", True),
        ("timeout", "", True),
        ("usage_limit", "429 insufficient_quota; purchase more credits", False),
        ("cli_error", "403 unauthorized", False),
        ("invalid_output", "schema invalid at frame 429", False),
        ("capacity_blocked", "storage unavailable", False),
    ],
)
def test_retry_only_transient_runner_failures(
    reason: str, message: str, expected: bool
) -> None:
    assert (
        transient_failure(
            {
                "turn_end_reason": reason,
                "runtime": {"runtime_errors": [{"message": message}]},
            }
        )
        is expected
    )
