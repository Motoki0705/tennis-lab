"""Account for existing attempts, including the last telemetry before a stop."""

from __future__ import annotations

import json
from collections import Counter
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import UUID

from src.tasks.annotation.migration.legacy_format.contracts import (
    read_json,
    sha256_file,
)

from .campaign import _attempt_stats

_TOKEN_KEYS = (
    "input_tokens",
    "cached_input_tokens",
    "cache_write_input_tokens",
    "output_tokens",
    "reasoning_output_tokens",
)


def _last_usage(path: Path, session: str) -> dict[str, int] | None:
    usage = None
    with path.open("rb") as stream:
        header = json.loads(stream.readline())
        if header.get("type") != "session_meta" or header["payload"]["id"] != session:
            raise ValueError(f"token telemetry session differs: {path}")
        for line in stream:
            if b'"token_count"' not in line or b'"total_token_usage"' not in line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                # The process may have stopped while writing the last line.
                if line.endswith(b"\n"):
                    raise
                break
            event = row.get("payload", {})
            if row.get("type") == "event_msg" and event.get("type") == "token_count":
                totals = (event.get("info") or {}).get("total_token_usage")
                if totals:
                    usage = {key: totals[key] for key in _TOKEN_KEYS if key in totals}
    return usage


def saved_usage(root: Path, attempts: list[Path], stop: float) -> list[dict[str, Any]]:
    results = []
    for path in attempts:
        stats = _attempt_stats(path)
        stats["usage_source"] = (
            "runner" if stats["usage"] is not None else "unavailable"
        )
        stats["wall_seconds_source"] = (
            "runner" if stats["wall_seconds"] is not None else "unavailable"
        )
        stats["path"] = path.relative_to(root).as_posix()
        result = path / "result.json"
        receipt = read_json(result) if result.is_file() else {}
        stats["result_sha256"] = sha256_file(result) if receipt else None
        started = receipt.get("started_at")
        if stats["wall_seconds"] is None and isinstance(started, (int, float)):
            stats["wall_seconds"] = max(0.0, stop - started)
            stats["wall_seconds_source"] = "stop_marker"
        session = stats["session_id"]
        home = receipt.get("contract", {}).get("runtime_home")
        if (
            stats["usage"] is None
            and isinstance(session, str)
            and isinstance(home, str)
            and isinstance(started, (int, float))
        ):
            session = str(UUID(session))
            day = datetime.fromtimestamp(started, UTC)
            paths = [
                rollout
                for offset in (-1, 0, 1)
                for rollout in (
                    Path(home)
                    / "sessions"
                    / (day + timedelta(days=offset)).strftime("%Y/%m/%d")
                ).glob(f"*-{session}.jsonl")
            ]
            if len(paths) > 1:
                raise ValueError(f"multiple token telemetry files for {session}")
            if paths and (usage := _last_usage(paths[0], session)) is not None:
                stats["usage"] = usage
                stats["usage_source"] = "last_transcript_count"
        results.append(stats)
    return results


def usage_summary(attempts: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "attempts_by_end_reason": Counter(
            attempt["exit_reason"] or attempt["result"] for attempt in attempts
        ),
        "attempts_by_usage_source": Counter(
            attempt["usage_source"] for attempt in attempts
        ),
        "attempts_by_wall_seconds_source": Counter(
            attempt["wall_seconds_source"] for attempt in attempts
        ),
        "billing_amount": None,
        "token_totals_are_observed_lower_bounds": any(
            attempt["usage_source"] != "runner" for attempt in attempts
        ),
    }
