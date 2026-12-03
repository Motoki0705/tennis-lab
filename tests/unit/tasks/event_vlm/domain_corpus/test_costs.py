"""Use saved runner receipts to test corpus cost accounting without paid calls."""

from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from src.tasks.event_vlm.domain_corpus.costs import (
    CodexRunCost,
    ObservedCost,
    load_codex_run_cost,
    summarize_codex_cost,
)


def _runtime_result(
    run_id: str,
    *,
    counts: dict[str, int] | None = None,
    result: str = "completed",
    spawned: bool = True,
) -> dict[str, Any]:
    usage = (
        {"status": "observed", "value": counts, "source": "turn.completed"}
        if counts is not None
        else {"status": "unavailable", "value": None, "reason": "no completion event"}
    )
    return {
        "schema_version": 1,
        "run_id": run_id,
        "contract": {"settings": {"agent": "codex"}},
        "runtime": {"usage": usage},
        "started_at": 1_795_000_000,
        "finished_at": 1_795_000_017.5,
        "result": result,
        "agent_spawned": spawned,
    }


def _load(tmp_path: Path, payload: dict[str, Any]) -> CodexRunCost:
    path = tmp_path / "result.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return load_codex_run_cost(path)


def test_cost_report_from_common_runner_counts_completed_attempt_once(
    tmp_path: Path,
) -> None:
    counter = {
        "input_tokens": 7_500_000,
        "cached_input_tokens": 7_400_000,
        "output_tokens": 2500,
        "reasoning_output_tokens": 1000,
    }
    first = _load(tmp_path, _runtime_result("one", counts=counter))
    second = _load(
        tmp_path,
        _runtime_result(
            "two",
            counts={"input_tokens": 100, "cached_input_tokens": 0, "output_tokens": 50},
        ),
    )
    blocked = _load(
        tmp_path, _runtime_result("blocked", result="failed", spawned=False)
    )
    report = summarize_codex_cost(
        [first, second, blocked, first],
        ["rule-19", "rule-19", "rule-22"],
        observed_cost=ObservedCost(
            amount=Decimal("3.25"), unit="credits", evidence="Pilot billing export"
        ),
    )
    assert report["invocation_count"] == 2
    assert report["worker_elapsed_seconds"] == 35.0
    assert len(report["runs"]) == 3
    assert report["runs"][0]["usage_unavailable_reason"] == "no completion event"
    assert report["runs"][1]["uncached_input_tokens"] == 100_000
    assert report["token_totals"] == {
        "input_tokens": 7_500_100,
        "cached_input_tokens": 7_400_000,
        "uncached_input_tokens": 100_100,
        "output_tokens": 2550,
    }
    assert report["verified_knowledge_ids"] == ["rule-19", "rule-22"]
    assert report["tokens_per_knowledge_id"]["output_tokens"] == 1275
    assert report["cost_per_knowledge_id"] == "1.625"
    assert report["observed_cost"]["unit"] == "credits"
    json.dumps(report, allow_nan=False)


def test_missing_cache_count_does_not_hide_observed_total_and_output(
    tmp_path: Path,
) -> None:
    run = _load(
        tmp_path,
        _runtime_result("one", counts={"input_tokens": 51, "output_tokens": 9}),
    )
    report = summarize_codex_cost([run], ["rule-19"])
    assert report["token_totals"] == {
        "input_tokens": 51,
        "cached_input_tokens": None,
        "uncached_input_tokens": None,
        "output_tokens": 9,
    }
    assert report["tokens_per_knowledge_id"]["uncached_input_tokens"] is None
    assert report["cost_per_knowledge_id"] is None
    assert "cached_input_tokens" in report["runs"][0]["usage_unavailable_reason"]


def test_failed_invocation_counts_even_when_usage_is_unavailable(
    tmp_path: Path,
) -> None:
    failed = _load(tmp_path, _runtime_result("failed", result="failed"))
    complete = _load(
        tmp_path,
        _runtime_result(
            "one",
            counts={"input_tokens": 51, "cached_input_tokens": 31, "output_tokens": 9},
        ),
    )
    report = summarize_codex_cost([failed, complete], [])
    assert report["invocation_count"] == 2
    assert report["worker_elapsed_seconds"] == 35.0
    assert all(total is None for total in report["token_totals"].values())
    assert report["runs"][1]["uncached_input_tokens"] == 20
    assert report["verified_knowledge_ids"] == []
    assert report["cost_per_knowledge_id"] is None


@pytest.mark.parametrize(
    ("updates", "message"),
    [
        ({"result": "running"}, "terminal v1"),
        ({"finished_at": None}, "finite runner start and finish"),
        ({"agent_spawned": False}, "requires a launched Codex process"),
    ],
)
def test_invalid_runtime_receipts_fail(
    tmp_path: Path, updates: dict[str, object], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        _load(tmp_path, _runtime_result("one") | updates)


@pytest.mark.parametrize("cached", [11, True])
def test_invalid_cache_counter_is_rejected(tmp_path: Path, cached: int) -> None:
    with pytest.raises(ValueError, match="cached input|valid integer"):
        _load(
            tmp_path,
            _runtime_result(
                "one",
                counts={
                    "input_tokens": 10,
                    "cached_input_tokens": cached,
                    "output_tokens": 2,
                },
            ),
        )


def test_conflicting_result_for_same_run_cannot_be_silently_deduplicated(
    tmp_path: Path,
) -> None:
    failed = _load(tmp_path, _runtime_result("same", result="failed"))
    complete = _load(
        tmp_path,
        _runtime_result(
            "same",
            counts={"input_tokens": 51, "cached_input_tokens": 31, "output_tokens": 9},
        ),
    )
    with pytest.raises(ValueError, match="conflicting Codex run evidence"):
        summarize_codex_cost([complete, failed], [])
