from datetime import UTC, datetime
from pathlib import Path

from src.tasks.event_vlm.web_events.stopped_usage import saved_usage, usage_summary
from src.utils.io import write_json_atomic


def test_interrupted_attempt_keeps_last_cumulative_tokens_and_observed_time(
    tmp_path: Path,
) -> None:
    root = tmp_path / "campaign"
    path = root / "clips/clip/audit/attempt-0001"
    started = datetime(2026, 12, 2, tzinfo=UTC).timestamp()
    session = "01a234ea-c529-7b93-8f6e-0d136c9f3c0c"
    write_json_atomic(
        path / "result.json",
        {
            "result": "failed",
            "turn_end_reason": "stopped",
            "started_at": started,
            "runtime": {"session_id": session, "usage": {"value": None}},
            "contract": {"runtime_home": str(tmp_path)},
        },
    )
    rollout = tmp_path / "sessions/2026/12/02" / f"rollout-{session}.jsonl"
    rollout.parent.mkdir(parents=True)
    rollout.write_text(
        f'{{"type":"session_meta","payload":{{"id":"{session}"}}}}\n'
        '{"type":"event_msg","payload":{"type":"token_count","info":'
        '{"total_token_usage":{"input_tokens":100,"output_tokens":20}}}}\n'
        '{"type":"event_msg","payload":{"type":"token_count","info":'
        '{"total_token_usage":{"input_tokens":250,"cached_input_tokens":90,"output_tokens":30}}}}\n'
        '{"type":"event_msg","payload":{"type":"token_count","info":{"total_token_usage"'
    )
    [attempt] = saved_usage(root, [path], started + 15)
    assert attempt["usage"] == {
        "input_tokens": 250,
        "cached_input_tokens": 90,
        "output_tokens": 30,
    }
    assert attempt["usage_source"] == "last_transcript_count"
    assert attempt["wall_seconds"] == 15
    assert attempt["wall_seconds_source"] == "stop_marker"
    assert usage_summary([attempt])["token_totals_are_observed_lower_bounds"]
    assert usage_summary([attempt])["billing_amount"] is None
