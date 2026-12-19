"""Cost accounting from the common Codex runner's per-invocation receipts."""

from __future__ import annotations

import math
from collections.abc import Iterable
from decimal import Decimal
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import Field, StrictBool

from src.utils.io import load_json

from .schemas import CorpusRecord, Identifier, NonEmpty
from .store import validate_id

TokenCount = Annotated[int, Field(strict=True, ge=0)]


class CodexRunCost(CorpusRecord):
    run_id: Identifier
    result: Literal["completed", "failed"]
    agent_spawned: StrictBool
    elapsed_seconds: Annotated[float, Field(ge=0, allow_inf_nan=False)]
    input_tokens: TokenCount | None = None
    cached_input_tokens: TokenCount | None = None
    output_tokens: TokenCount | None = None
    usage_unavailable_reason: NonEmpty | None = None

    def model_post_init(self, context: Any) -> None:
        if self.cached_input_tokens is not None and (
            self.input_tokens is None or self.cached_input_tokens > self.input_tokens
        ):
            raise ValueError("cached input must be part of total input")
        if not self.agent_spawned and (
            self.result == "completed"
            or self.input_tokens is not None
            or self.output_tokens is not None
        ):
            raise ValueError("completion or usage requires a launched Codex process")

    @property
    def uncached_input_tokens(self) -> int | None:
        if self.input_tokens is None or self.cached_input_tokens is None:
            return None
        return self.input_tokens - self.cached_input_tokens


class ObservedCost(CorpusRecord):
    amount: Annotated[Decimal, Field(ge=0, allow_inf_nan=False)]
    unit: Literal["credits", "USD"]
    evidence: NonEmpty


def load_codex_run_cost(result_path: Path) -> CodexRunCost:
    """Read a terminal result.json from research_run.sh, including failed runs."""
    result = load_json(result_path)
    try:
        if (
            result["schema_version"] != 1
            or result["contract"]["settings"]["agent"] != "codex"
            or result["result"] not in {"completed", "failed"}
        ):
            raise ValueError("expected a terminal v1 Codex runner result")
        started, finished = result["started_at"], result["finished_at"]
        if any(
            type(value) not in (int, float) or not math.isfinite(value)
            for value in (started, finished)
        ):
            raise ValueError("expected finite runner start and finish times")

        usage = result["runtime"]["usage"]
        input_tokens = cached_input_tokens = output_tokens = reason = None
        if usage["status"] == "observed" and usage["source"] == "turn.completed":
            counters = usage["value"]
            input_tokens = counters["input_tokens"]
            output_tokens = counters["output_tokens"]
            if input_tokens is None or output_tokens is None:
                raise ValueError("observed usage requires input and output counts")
            cached_input_tokens = counters.get("cached_input_tokens")
            if cached_input_tokens is None:
                reason = "turn.completed did not report cached_input_tokens"
        elif usage["status"] == "unavailable":
            reason = usage["reason"]
            if usage["value"] is not None or not reason:
                raise ValueError("unavailable usage requires a reason and a null value")
        else:
            raise ValueError("expected observed turn usage or an unavailability reason")

        return CodexRunCost(
            run_id=result["run_id"],
            result=result["result"],
            agent_spawned=result["agent_spawned"],
            elapsed_seconds=finished - started,
            input_tokens=input_tokens,
            cached_input_tokens=cached_input_tokens,
            output_tokens=output_tokens,
            usage_unavailable_reason=reason,
        )
    except (AttributeError, KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{result_path}: invalid Codex runner result ({exc})") from exc


def summarize_codex_cost(
    runs: Iterable[CodexRunCost],
    verified_knowledge_ids: Iterable[str],
    *,
    observed_cost: ObservedCost | None = None,
) -> dict[str, Any]:
    """Return the JSON report for one measured stage or a combined pilot."""
    by_id: dict[str, CodexRunCost] = {}
    for candidate in runs:
        run = CodexRunCost.model_validate(candidate.model_dump())
        if by_id.setdefault(run.run_id, run) != run:
            raise ValueError(f"conflicting Codex run evidence for {run.run_id}")

    collected = [by_id[key] for key in sorted(by_id)]
    invocations = [run for run in collected if run.agent_spawned]
    records = [
        {
            **run.model_dump(mode="json"),
            "uncached_input_tokens": run.uncached_input_tokens,
        }
        for run in collected
    ]
    totals = {}
    for field in (
        "input_tokens",
        "cached_input_tokens",
        "uncached_input_tokens",
        "output_tokens",
    ):
        values = [
            row[field]
            for row in records
            if row["agent_spawned"] and row[field] is not None
        ]
        totals[field] = sum(values) if len(values) == len(invocations) else None

    ids = sorted({validate_id(value) for value in verified_knowledge_ids})
    count = len(ids)
    return {
        "schema_version": "domain_corpus.codex_cost.v1",
        "invocation_count": len(invocations),
        "worker_elapsed_seconds": math.fsum(run.elapsed_seconds for run in invocations),
        "runs": records,
        "token_totals": totals,
        "verified_knowledge_ids": ids,
        "tokens_per_knowledge_id": {
            name: value / count if count and value is not None else None
            for name, value in totals.items()
        },
        "observed_cost": observed_cost.model_dump(mode="json")
        if observed_cost
        else None,
        "cost_per_knowledge_id": (
            str(observed_cost.amount / count) if observed_cost and count else None
        ),
    }
