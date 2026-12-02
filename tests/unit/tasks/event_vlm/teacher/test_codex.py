import json
from pathlib import Path

from src.tasks.event_vlm.teacher.codex import read_stream


def test_completed_turn_with_tool_activity_cannot_be_used_as_visual_evidence(
    tmp_path: Path,
) -> None:
    events = tmp_path / "events.jsonl"
    events.write_text(
        "\n".join(
            json.dumps(row)
            for row in (
                {"type": "thread.started", "thread_id": "the-session"},
                {"type": "item.completed", "item": {"type": "web_search"}},
                {
                    "type": "turn.completed",
                    "usage": {
                        "input_tokens": 100,
                        "cached_input_tokens": 20,
                        "output_tokens": 10,
                    },
                },
            )
        ),
        encoding="utf-8",
    )
    result = read_stream(events, tmp_path / "stderr")
    assert result.error == "Visual session used forbidden tools: ['web_search']"
    assert result.usage is not None and result.usage.cached_input_tokens == 20
