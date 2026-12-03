import json
import os
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import pytest

from src.tasks.event_vlm.teacher.codex import Attempt, Codex, CodexSettings, read_stream
from src.tasks.event_vlm.teacher.planning import digest
from src.tasks.event_vlm.teacher.prompts import Adjudication
from src.utils.io import write_json_atomic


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


@pytest.mark.parametrize(
    "missing_receipt", [False, True], ids=["old_parser", "missing_receipt"]
)
def test_resume_recovers_completed_turn_without_another_invocation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    missing_receipt: bool,
) -> None:
    settings = CodexSettings("model", "max", "default", "codex-cli 0.172.0")
    directory = tmp_path / "adjudicate"
    attempt_dir = directory / "attempt-00001"
    attempt_dir.mkdir(parents=True)
    prompt = "Decide based on the shared and extended image sheets."
    prompt_pin = digest(prompt)
    (attempt_dir / "prompt.txt").write_text(prompt, encoding="utf-8")
    write_json_atomic(
        attempt_dir / "request.json",
        {
            "prompt_sha256": prompt_pin,
            "schema_sha256": digest(
                json.dumps(Adjudication.model_json_schema(), sort_keys=True)
            ),
            "images": [],
            "settings": asdict(settings),
        },
    )
    previous = Attempt(
        attempt_id=f"{digest('candidate')}/adjudicate/attempt-00001",
        candidate_id="candidate",
        stage="adjudicate",
        started_at=datetime(2026, 12, 2, 4, tzinfo=UTC),
        finished_at=datetime(2026, 12, 2, 4, 5, tzinfo=UTC),
        elapsed_s=300.0,
        session_id="original-session",
        exit_code=0,
        rate_limited=False,
        retry_delay_s=0,
        usage=None,
        error="Invalid Codex event stream: extra inputs",
        prompt_sha256=prompt_pin,
        response_sha256=None,
        code_commit="before",
    )
    write_json_atomic(
        attempt_dir / "started.json",
        previous.model_dump(
            mode="json",
            include={
                "attempt_id",
                "candidate_id",
                "stage",
                "started_at",
                "code_commit",
            },
        ),
    )
    if not missing_receipt:
        write_json_atomic(
            attempt_dir / "attempt.json", previous.model_dump(mode="json")
        )
    value = {"verdict": "exclude", "reason": "Side f82 is occluded."}
    write_json_atomic(attempt_dir / "response.json", value)
    events = [
        {"type": "thread.started", "thread_id": "original-session"},
        {"type": "turn.started"},
        {
            "type": "item.completed",
            "item": {
                "type": "agent_message",
                "text": (attempt_dir / "response.json").read_text().strip(),
            },
        },
        {
            "type": "turn.completed",
            "usage": {
                "input_tokens": 61,
                "cached_input_tokens": 24,
                "cache_write_input_tokens": 0,
                "output_tokens": 17,
                "reasoning_output_tokens": 11,
                "additional_metric": 1,
            },
        },
    ]
    events_path = attempt_dir / "events.jsonl"
    events_path.write_text("\n".join(map(json.dumps, events)), encoding="utf-8")
    assert previous.finished_at is not None
    completed_at = previous.finished_at.timestamp()
    os.utime(events_path, (completed_at, completed_at))

    def forbidden_invocation(*args: object, **kwargs: object) -> None:
        pytest.fail("A completed billed session was executed another time")

    monkeypatch.setattr(Codex, "_invoke", forbidden_invocation)
    adjudication, receipt = Codex(settings, "after").call(
        directory, "candidate", "adjudicate", prompt, (), Adjudication
    )
    assert adjudication.model_dump(mode="json") == value
    assert receipt.session_id == "original-session" and receipt.elapsed_s == 300.0
    assert receipt.row()["uncached_input_tokens"] == 37
    assert receipt.usage is not None and receipt.usage.reasoning_output_tokens == 11
    assert receipt.attempt_id == previous.attempt_id
    if missing_receipt:
        assert receipt.exit_code is None
        assert (
            receipt.recovered_from_error
            and "Missing attempt.json" in receipt.recovered_from_error
        )
    else:
        assert receipt.recovered_from_error == previous.error
    assert (receipt.code_commit, receipt.recovery_code_commit) == ("before", "after")
    assert receipt.response_sha256 is not None


def test_replay_only_refuses_to_start_a_missing_stage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unexpected_invocation(*args: object, **kwargs: object) -> None:
        pytest.fail("Replay tried to invoke Codex")

    monkeypatch.setattr(Codex, "_invoke", unexpected_invocation)
    codex = Codex(
        CodexSettings("model", "max", "default", "test"), "head", replay_only=True
    )
    with pytest.raises(ValueError, match="No verified archived adjudicate response"):
        codex.call(
            tmp_path / "missing", "candidate", "adjudicate", "prompt", (), Adjudication
        )
